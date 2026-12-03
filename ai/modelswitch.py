"""模型切换与参数作用域。

围绕六项行为提供实现：

1. 渲染按模型能力：切换模型后，用目标模型的能力重新渲染历史消息。
2. 参数按会话作用域：每个会话独立保存参数覆盖值，互不影响。
3. 生成按切换中断：切换模型时终止旧生成，残留输出仍归旧模型。
4. 选择按会话持久化：会话固定的模型写入会话存储，重新加载后恢复。
5. 参数按能力校验：参数超出模型支持范围时返回具体字段与区间。
6. 错误按具体原因：校验与请求失败映射为具体错误码、字段与说明。

顶层 ``msw_*`` 函数是便捷入口，可单独使用；``ModelSwitchEngine`` 把六项能力
组合成一个可审计、可重放的引擎。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_MODELS",
    "GLOBAL_DEFAULTS",
    "Generation",
    "GenerationAbortedError",
    "GenerationStateError",
    "ModelCard",
    "ModelSwitchEngine",
    "ModelSwitchError",
    "ParamLimit",
    "ParamScope",
    "ParamValidationError",
    "PersistenceError",
    "SessionStore",
    "SwitchController",
    "UnknownModelError",
    "UnsupportedCapabilityError",
    "build_modelswitch",
    "determinism_modelswitch",
    "error_detail",
    "fallback_modelswitch",
    "fingerprint",
    "msw_abort_on_switch",
    "msw_capability_render",
    "msw_error_detail",
    "msw_param_scope",
    "msw_param_validate",
    "msw_session_persist",
    "render_for_model",
    "validate_params",
    "load_modelswitch",
    "render_modelswitch",
    "validate_modelswitch",
    "metrics_modelswitch",
    "audit_modelswitch",
    "replay_modelswitch",
]

DEFAULT_MODEL_ID = "model-alpha"

GLOBAL_DEFAULTS: dict[str, Any] = {
    "temperature": 0.7,
    "max_tokens": 1024,
}

BASE_PARAM_LIMITS: dict[str, dict[str, Any]] = {
    "temperature": {"min": 0.0, "max": 2.0, "kind": "number"},
    "max_tokens": {"min": 1, "max": 8192, "kind": "integer"},
}

TOOL_CALL_TYPES = frozenset({"tool_use", "tool_call", "function_call"})
TOOL_RESULT_TYPES = frozenset({"tool_result", "tool_call_result", "function_result"})
IMAGE_TYPES = frozenset({"image", "image_url", "input_image"})
THINKING_TYPES = frozenset({"thinking", "redacted_thinking", "reasoning"})

#: 未显式传入模型注册表时使用的示例模型，仅用于演示与兜底。
DEFAULT_MODELS: dict[str, dict[str, Any]] = {
    "model-alpha": {
        "capabilities": ["tools", "vision", "thinking", "streaming"],
        "param_limits": {
            "temperature": {"min": 0.0, "max": 1.0, "kind": "number"},
            "max_tokens": {"min": 1, "max": 4096, "kind": "integer"},
        },
    },
    "model-beta": {
        "capabilities": ["tools", "streaming"],
        "param_limits": {
            "temperature": {"min": 0.0, "max": 0.8, "kind": "number"},
            "max_tokens": {"min": 1, "max": 2048, "kind": "integer"},
        },
    },
    "model-gamma": {
        "capabilities": ["vision", "streaming"],
        "param_limits": {
            "temperature": {"min": 0.0, "max": 1.2, "kind": "number"},
            "max_tokens": {"min": 1, "max": 1024, "kind": "integer"},
        },
    },
    "model-delta": {
        "capabilities": [],
        "param_limits": {
            "temperature": {"min": 0.0, "max": 0.5, "kind": "number"},
            "max_tokens": {"min": 1, "max": 1024, "kind": "integer"},
        },
    },
}

# --- 错误类型 ---------------------------------------------------------------


class ModelSwitchError(Exception):
    """所有可结构化上报的领域错误基类。"""

    code = "modelswitch_error"
    retryable = False
    action = "inspect_error"

    def __init__(self, message: str | None = None, **details: Any) -> None:
        self.message = message or self.code
        super().__init__(self.message)
        self.details = details

    def to_detail(self) -> dict[str, Any]:
        detail = {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "action": self.action,
        }
        detail.update({key: value for key, value in self.details.items() if value is not None})
        return detail


class UnknownModelError(ModelSwitchError):
    code = "unknown_model"
    action = "select_supported_model"

    def __init__(self, model_id: Any, available: Sequence[str] | None = None) -> None:
        super().__init__(
            f"未知模型 {model_id!r}",
            model_id=model_id,
            available=sorted(available) if available else None,
        )


class UnsupportedCapabilityError(ModelSwitchError):
    code = "unsupported_capability"
    action = "switch_model_or_degrade"

    def __init__(
        self,
        model_id: Any,
        capability: str,
        fallback_model: str | None = None,
        block_type: str | None = None,
    ) -> None:
        super().__init__(
            f"模型 {model_id!r} 不支持能力 {capability!r}",
            model_id=model_id,
            capability=capability,
            fallback_model=fallback_model,
            block_type=block_type,
        )


class ParamValidationError(ModelSwitchError):
    code = "param_validation_failed"
    action = "adjust_params"

    def __init__(self, model_id: Any, errors: Sequence[Mapping[str, Any]]) -> None:
        self.errors = [dict(item) for item in errors]
        fields = sorted({str(item.get("field")) for item in self.errors if item.get("field")})
        super().__init__(
            "参数校验失败："
            + ("; ".join(str(item.get("message")) for item in self.errors) or "参数不合法"),
            model_id=model_id,
            errors=self.errors,
            fields=fields,
        )

    def to_detail(self) -> dict[str, Any]:
        detail = super().to_detail()
        detail["errors"] = list(self.errors)
        return detail


class GenerationAbortedError(ModelSwitchError):
    code = "generation_aborted"
    action = "start_new_generation"
    retryable = True

    def __init__(
        self,
        generation_id: Any,
        session_id: Any = None,
        model_id: Any = None,
        reason: str = "model_switched",
    ) -> None:
        super().__init__(
            f"生成 {generation_id!r} 已被中断（{reason}），不再接受新的输出",
            generation_id=generation_id,
            session_id=session_id,
            model_id=model_id,
            reason=reason,
        )


class GenerationStateError(ModelSwitchError):
    code = "generation_inactive"
    action = "start_new_generation"

    def __init__(self, generation_id: Any, status: str) -> None:
        super().__init__(
            f"生成 {generation_id!r} 状态为 {status}，无法继续",
            generation_id=generation_id,
            status=status,
        )


class PersistenceError(ModelSwitchError):
    code = "persistence_failed"
    action = "check_storage"
    retryable = True

    def __init__(self, path: Any, reason: str, **details: Any) -> None:
        super().__init__(
            f"会话持久化失败（{path}）：{reason}",
            path=str(path),
            reason=reason,
            **details,
        )


ERROR_CATALOG: dict[str, dict[str, Any]] = {
    "unknown_model": {
        "message": "所选模型不存在或未注册",
        "retryable": False,
        "action": "select_supported_model",
    },
    "unsupported_capability": {
        "message": "当前模型不支持该消息所需的能力",
        "retryable": False,
        "action": "switch_model_or_degrade",
    },
    "param_validation_failed": {
        "message": "参数超出模型支持范围",
        "retryable": False,
        "action": "adjust_params",
    },
    "generation_aborted": {
        "message": "生成已因模型切换中断",
        "retryable": True,
        "action": "start_new_generation",
    },
    "generation_inactive": {
        "message": "生成已结束，无法继续写入",
        "retryable": False,
        "action": "start_new_generation",
    },
    "persistence_failed": {
        "message": "会话状态无法写入或读取",
        "retryable": True,
        "action": "check_storage",
    },
    "invalid_argument": {
        "message": "请求参数类型或结构不合法",
        "retryable": False,
        "action": "fix_request",
    },
    "internal_error": {
        "message": "内部错误",
        "retryable": False,
        "action": "inspect_error",
    },
}

# --- 模型能力与参数限制 -----------------------------------------------------


def _limit_kind(name: str, spec: Mapping[str, Any]) -> str:
    kind = str(spec.get("kind") or spec.get("type") or "").lower()
    if kind in {"int", "integer"}:
        return "integer"
    if kind:
        return kind
    return "integer" if name == "max_tokens" else "number"


@dataclass(frozen=True)
class ParamLimit:
    """单个参数在某个模型上的取值约束。"""

    minimum: float
    maximum: float
    kind: str = "number"

    def allows(self, value: Any) -> bool:
        if self.kind == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                return False
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return self.minimum <= value <= self.maximum

    def as_dict(self) -> dict[str, Any]:
        return {"min": self.minimum, "max": self.maximum, "kind": self.kind}


@dataclass(frozen=True)
class ModelCard:
    """模型能力与参数支持范围。"""

    model_id: str
    capabilities: frozenset[str]
    param_limits: Mapping[str, ParamLimit]

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    def limit_for(self, name: str) -> ParamLimit | None:
        return self.param_limits.get(name)

    def as_dict(self) -> dict[str, Any]:
        return {
            "capabilities": sorted(self.capabilities),
            "param_limits": {name: limit.as_dict() for name, limit in self.param_limits.items()},
        }


def _normalise_limit(name: str, spec: Any) -> ParamLimit:
    if isinstance(spec, ParamLimit):
        return spec
    if isinstance(spec, Mapping):
        return ParamLimit(
            minimum=spec.get("min", spec.get("minimum", 0)),
            maximum=spec.get("max", spec.get("maximum", 0)),
            kind=_limit_kind(name, spec),
        )
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)) and len(spec) == 2:
        return ParamLimit(minimum=spec[0], maximum=spec[1], kind=_limit_kind(name, {}))
    raise ModelSwitchError(f"无法解析参数限制：{name}={spec!r}", parameter=name, spec=repr(spec))


def _normalise_model(model_id: str, spec: Any) -> ModelCard:
    if isinstance(spec, ModelCard):
        if spec.model_id != model_id:
            return ModelCard(model_id, spec.capabilities, spec.param_limits)
        return spec
    if not isinstance(spec, Mapping):
        raise ModelSwitchError(f"无法解析模型定义：{model_id}={spec!r}")
    capabilities = spec.get("capabilities", spec.get("features", ()))
    if isinstance(capabilities, str):
        capabilities = [capabilities]
    limits_spec = spec.get("param_limits")
    if limits_spec is None:
        limits_spec = BASE_PARAM_LIMITS
    limits = {name: _normalise_limit(name, raw) for name, raw in limits_spec.items()}
    return ModelCard(model_id, frozenset(str(item) for item in capabilities), limits)


def _normalise_models(raw: Any) -> dict[str, ModelCard]:
    if raw is None:
        raw = DEFAULT_MODELS
    if isinstance(raw, Mapping):
        if not all(isinstance(value, (Mapping, ModelCard)) for value in raw.values()):
            raise ModelSwitchError(
                "模型注册表必须是模型 ID 到模型定义的映射",
                invalid_values=[str(key) for key, value in raw.items() if not isinstance(value, (Mapping, ModelCard))],
            )
        return {str(key): _normalise_model(str(key), value) for key, value in raw.items()}
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        registry: dict[str, ModelCard] = {}
        for item in raw:
            if not isinstance(item, Mapping):
                raise ModelSwitchError("模型列表中的每一项都必须是映射")
            model_id = item.get("model_id", item.get("id"))
            if model_id is None:
                raise ModelSwitchError("模型列表中的每一项都需要 model_id")
            registry[str(model_id)] = _normalise_model(str(model_id), item)
        return registry
    raise ModelSwitchError("模型注册表格式不受支持")


# --- 序列化工具 -------------------------------------------------------------


def _json_default(value: Any) -> Any:
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "as_dict"):
        return value.as_dict()
    return str(value)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_json_default)


def fingerprint(value: Any) -> str:
    """返回任意可序列化值的稳定指纹，便于校验确定性。"""

    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _session_key(session_id: Any) -> str:
    if session_id is None:
        return "default"
    return str(session_id)


def _coerce_events(events: Any, default: Sequence[Mapping[str, Any]]) -> list[Any]:
    if events is None:
        return list(default)
    if isinstance(events, Mapping):
        return [dict(events)]
    if isinstance(events, Sequence) and not isinstance(events, (str, bytes, bytearray)):
        return list(events)
    return [{"kind": "raw", "value": repr(events)}]


def _copy(value: Any) -> Any:
    return copy.deepcopy(value)


def _param_error(
    code: str,
    field: str | None,
    message: str,
    *,
    value: Any = None,
    allowed: Any = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "field": field,
        "message": message,
        "value": value,
        "allowed": allowed,
    }


# --- 渲染 --------------------------------------------------------------------

CAPABILITY_REQUIREMENTS: dict[str, str] = {
    "tool_use": "tools",
    "tool_call": "tools",
    "function_call": "tools",
    "tool_result": "tools",
    "tool_call_result": "tools",
    "function_result": "tools",
    "image": "vision",
    "image_url": "vision",
    "input_image": "vision",
    "audio": "audio",
    "audio_url": "audio",
    "thinking": "thinking",
    "redacted_thinking": "thinking",
    "reasoning": "thinking",
}

PLAIN_TEXT_LABELS: dict[str, str] = {
    "tool_use": "工具调用",
    "tool_call": "工具调用",
    "function_call": "工具调用",
    "tool_result": "工具结果",
    "tool_call_result": "工具结果",
    "function_result": "工具结果",
}


def _block_capability(block_type: str) -> str | None:
    return CAPABILITY_REQUIREMENTS.get(block_type)


def _block_text(block: Mapping[str, Any]) -> str:
    for key in ("text", "content", "output", "input", "arguments", "args", "value"):
        if key in block:
            value = block[key]
            if isinstance(value, str):
                return value
            try:
                return _canonical(value)
            except (TypeError, ValueError):
                return str(value)
    return ""


def _plain_tool_text(block: Mapping[str, Any]) -> str:
    block_type = str(block.get("type"))
    label = PLAIN_TEXT_LABELS.get(block_type, block_type)
    name = block.get("name") or block.get("tool_name") or block.get("tool_call_id") or ""
    body = _block_text(block)
    if name and body:
        return f"[{label}] {name}: {body}"
    if name:
        return f"[{label}] {name}"
    return f"[{label}] {body}".strip()


def _degraded_text(block: Mapping[str, Any], model: ModelCard, capability: str) -> str:
    if str(block.get("type")) in PLAIN_TEXT_LABELS:
        return _plain_tool_text(block)
    label = {
        "vision": "图片",
        "thinking": "思考过程",
        "audio": "音频",
        "tools": "工具调用",
    }.get(capability, str(block.get("type")))
    detail = _block_text(block)
    reason = f"{model.model_id} 不支持 {capability}"
    if detail:
        return f"[{label}已降级为纯文本：{reason}] {detail}"
    return f"[{label}已降级为纯文本：{reason}]"


def _coerce_content(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, Mapping):
        return [dict(content)]
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        blocks: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                blocks.append({"type": "text", "text": item})
            elif isinstance(item, Mapping):
                blocks.append(dict(item))
            else:
                blocks.append({"type": "text", "text": str(item)})
        return blocks
    return [{"type": "text", "text": str(content)}]


def _coerce_messages(messages: Any) -> list[dict[str, Any]]:
    """把任意输入整理为消息列表，保证单值输入也能得到确定结果。"""

    if messages is None:
        return []
    if isinstance(messages, Mapping):
        if "role" in messages or "content" in messages:
            return [dict(messages)]
        return [{"role": "user", "content": _coerce_content(messages)}]
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes, bytearray)):
        result: list[dict[str, Any]] = []
        for item in messages:
            if isinstance(item, Mapping) and ("role" in item or "content" in item):
                message = dict(item)
                message["content"] = _coerce_content(message.get("content"))
                message.setdefault("role", "user")
                result.append(message)
            else:
                result.append({"role": "user", "content": _coerce_content(item)})
        return result
    return [{"role": "user", "content": _coerce_content(messages)}]


def _lookup_model(models: Any, model_id: Any) -> ModelCard:
    registry = _normalise_models(models)
    if not registry:
        raise UnknownModelError(model_id, [])
    if model_id is None:
        if DEFAULT_MODEL_ID in registry:
            return registry[DEFAULT_MODEL_ID]
        return next(iter(registry.values()))
    key = str(model_id)
    if key not in registry:
        raise UnknownModelError(model_id, registry.keys())
    return registry[key]


def _render_message(
    message: Mapping[str, Any],
    model: ModelCard,
    *,
    message_index: int,
    degraded: list[dict[str, Any]],
) -> dict[str, Any]:
    rendered = {key: _copy(value) for key, value in message.items() if key != "content"}
    rendered.setdefault("role", "user")
    blocks: list[dict[str, Any]] = []
    for block_index, block in enumerate(_coerce_content(message.get("content"))):
        block_type = str(block.get("type", "text"))
        capability = _block_capability(block_type)
        if capability is None or model.supports(capability):
            blocks.append(_copy(block))
            continue
        text_block = {
            "type": "text",
            "text": _degraded_text(block, model, capability),
            "degraded_from": block_type,
            "capability": capability,
        }
        blocks.append(text_block)
        degraded.append(
            {
                "message_index": message_index,
                "block_index": block_index,
                "from_type": block_type,
                "to_type": "text",
                "capability": capability,
                "model_id": model.model_id,
            }
        )
    rendered["content"] = blocks
    return rendered


def render_for_model(
    messages: Any,
    model_id: Any = None,
    *,
    models: Any = None,
) -> dict[str, Any]:
    """按目标模型能力重新渲染历史消息。

    支持的能力原样保留；不支持的能力统一降级为纯文本块，并在 ``degraded``
    中逐块记录，避免工具调用卡片被当成纯文本却无人知晓。
    """

    model = _lookup_model(models, model_id)
    source = _coerce_messages(messages)
    degraded: list[dict[str, Any]] = []
    rendered = [
        _render_message(message, model, message_index=index, degraded=degraded)
        for index, message in enumerate(source)
    ]
    required_set: set[str] = set()
    for message in source:
        for block in _coerce_content(message.get("content")):
            capability = _block_capability(str(block.get("type", "text")))
            if capability is not None:
                required_set.add(capability)
    required = sorted(required_set)
    result = {
        "model_id": model.model_id,
        "capabilities": sorted(model.capabilities),
        "messages": rendered,
        "degraded": degraded,
        "required_capabilities": required,
        "missing_capabilities": [cap for cap in required if not model.supports(cap)],
        "ok": True,
    }
    result["fingerprint"] = fingerprint(
        {"model_id": model.model_id, "messages": rendered, "degraded": degraded}
    )
    return result


# --- 参数校验 ---------------------------------------------------------------


def validate_params(
    params: Any,
    model_id: Any = None,
    *,
    models: Any = None,
) -> dict[str, Any]:
    """按模型能力校验参数，返回逐字段的具体原因而不是通用失败信息。"""

    model = _lookup_model(models, model_id)
    errors: list[dict[str, Any]] = []
    normalised: dict[str, Any] = {}

    if params is None:
        params = {}
    if not isinstance(params, Mapping):
        errors.append(
            _param_error(
                "invalid_params_type",
                None,
                f"参数必须是映射，收到 {type(params).__name__}",
                value=repr(params),
            )
        )
        params = {}

    for name, value in params.items():
        name = str(name)
        limit = model.limit_for(name)
        if limit is None:
            errors.append(
                _param_error(
                    "unknown_param",
                    name,
                    f"模型 {model.model_id} 不支持参数 {name}",
                    value=value,
                )
            )
            continue
        if not limit.allows(value):
            if limit.kind == "integer" and not isinstance(value, bool) and not isinstance(value, int):
                errors.append(
                    _param_error(
                        "invalid_type",
                        name,
                        f"参数 {name} 需要整数，收到 {type(value).__name__}",
                        value=value,
                        allowed={"kind": limit.kind},
                    )
                )
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                errors.append(
                    _param_error(
                        "out_of_range",
                        name,
                        f"参数 {name}={value} 超出模型 {model.model_id} 支持范围 "
                        f"[{limit.minimum}, {limit.maximum}]",
                        value=value,
                        allowed=limit.as_dict(),
                    )
                )
            else:
                errors.append(
                    _param_error(
                        "invalid_type",
                        name,
                        f"参数 {name} 需要 {limit.kind} 数值，收到 {type(value).__name__}",
                        value=value,
                        allowed={"kind": limit.kind},
                    )
                )
            continue
        normalised[name] = value

    result = {
        "valid": not errors,
        "model_id": model.model_id,
        "params": normalised,
        "errors": errors,
        "ok": not errors,
    }
    return result


def _raise_if_invalid(validation: Mapping[str, Any], model_id: Any) -> None:
    if not validation.get("valid"):
        raise ParamValidationError(model_id, validation.get("errors") or [])


# --- 会话参数作用域 ---------------------------------------------------------


class ParamScope:
    """按会话隔离的参数覆盖层。

    全局默认值不随时间变化；每个会话只保存自己的覆盖值。这样在新会话里修改
    参数不会回写到全局默认值，也不会影响其他会话。
    """

    def __init__(self, defaults: Mapping[str, Any] | None = None, *, models: Any = None) -> None:
        self._defaults = _copy(dict(defaults if defaults is not None else GLOBAL_DEFAULTS))
        self._overrides: dict[str, dict[str, Any]] = {}
        self._models = None if models is None else _normalise_models(models)

    @property
    def defaults(self) -> dict[str, Any]:
        return _copy(self._defaults)

    def overrides(self, session_id: Any = None) -> dict[str, Any]:
        return _copy(self._overrides.get(_session_key(session_id), {}))

    def raw(self, session_id: Any = None) -> dict[str, Any]:
        """未经校验的合并值：全局默认叠加上会话覆盖。"""

        return _copy({**self._defaults, **self._overrides.get(_session_key(session_id), {})})

    def effective(self, session_id: Any = None, model_id: Any = None) -> dict[str, Any]:
        """会话生效参数：全局默认 = 会话覆盖。校验失败时仍返回原值以便上报。"""

        overrides = self._overrides.get(_session_key(session_id), {})
        merged = {**self._defaults, **overrides}
        if model_id is None:
            return _copy(merged)
        validation = validate_params(merged, model_id, models=self._models)
        # 只保留通过校验的字段，非法值交由调用方通过校验结果处理。
        return {name: _copy(merged[name]) for name in validation["params"] if name in merged}

    def effective_with_errors(self, session_id: Any = None, model_id: Any = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        overrides = self._overrides.get(_session_key(session_id), {})
        merged = {**self._defaults, **overrides}
        if model_id is None:
            return _copy(merged), []
        validation = validate_params(merged, model_id, models=self._models)
        accepted = {name: _copy(merged[name]) for name in validation["params"] if name in merged}
        return accepted, validation["errors"]

    def set(
        self,
        session_id: Any,
        name: str,
        value: Any,
        *,
        model_id: Any = None,
        strict: bool = False,
    ) -> dict[str, Any]:
        scope_key = _session_key(session_id)
        validation: dict[str, Any] | None = None
        if model_id is not None:
            candidate = dict(self._overrides.get(scope_key, {}))
            candidate[str(name)] = value
            validation = validate_params(candidate, model_id, models=self._models)
            if not validation["valid"]:
                if strict:
                    _raise_if_invalid(validation, model_id)
                return {
                    "ok": False,
                    "applied": False,
                    "session_id": scope_key,
                    "model_id": str(model_id),
                    "errors": validation["errors"],
                }
        self._overrides.setdefault(scope_key, {})[str(name)] = value
        return {
            "ok": True,
            "applied": True,
            "session_id": scope_key,
            "model_id": None if model_id is None else str(model_id),
            "params": self.effective(scope_key),
            "errors": [],
        }

    def clear(self, session_id: Any = None) -> None:
        self._overrides.pop(_session_key(session_id), None)

    def export(self) -> dict[str, dict[str, Any]]:
        return _copy(self._overrides)

    def import_overrides(self, overrides: Mapping[str, Mapping[str, Any]]) -> None:
        self._overrides = {
            str(key): _copy(dict(value)) for key, value in (overrides or {}).items()
        }

    def as_dict(self, session_id: Any = None, *, model_id: Any = None) -> dict[str, Any]:
        scope_key = _session_key(session_id)
        return {
            "session_id": scope_key,
            "defaults": self.defaults,
            "overrides": self.overrides(scope_key),
            "params": self.effective(scope_key, model_id),
            "shared": False,
        }


# --- 会话模型选择持久化 -----------------------------------------------------


class SessionStore:
    """会话固定的模型选择，落盘后可在页面刷新后恢复。"""

    def __init__(self, path: Any = None, *, models: Any = None) -> None:
        self.path = None if path is None else Path(path)
        self._models = None if models is None else _normalise_models(models)
        self._lock = threading.RLock()
        self._data: dict[str, dict[str, Any]] = {}
        if self.path is not None and self.path.exists():
            self._data = self._read()

    def _read(self) -> dict[str, dict[str, Any]]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PersistenceError(self.path, f"读取会话状态失败：{exc}") from exc
        sessions = payload.get("sessions", payload) if isinstance(payload, Mapping) else {}
        if not isinstance(sessions, Mapping):
            raise PersistenceError(self.path, "会话状态格式不正确")
        return {str(key): dict(value) for key, value in sessions.items() if isinstance(value, Mapping)}

    def _write(self) -> None:
        if self.path is None:
            return
        payload = {"version": 1, "sessions": self._data}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle, temp_name = tempfile.mkstemp(prefix=".modelswitch-", dir=str(self.path.parent))
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2, default=_json_default)
            os.replace(temp_name, self.path)
        except OSError as exc:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise PersistenceError(self.path, f"写入会话状态失败：{exc}") from exc

    def get_model(self, session_id: Any) -> str | None:
        with self._lock:
            record = self._data.get(_session_key(session_id)) or {}
            return record.get("model_id")

    def pin_model(self, session_id: Any, model_id: Any, *, params: Any = None) -> dict[str, Any]:
        with self._lock:
            model = _lookup_model(self._models, model_id)
            scope_key = _session_key(session_id)
            record = self._data.setdefault(scope_key, {})
            record["model_id"] = model.model_id
            record["capabilities"] = sorted(model.capabilities)
            if params is not None:
                record["params"] = _copy(dict(params))
            self._write()
            return self.snapshot(scope_key)

    def clear_model(self, session_id: Any) -> None:
        with self._lock:
            record = self._data.get(_session_key(session_id))
            if not record:
                return
            record.pop("model_id", None)
            record.pop("capabilities", None)
            record.pop("params", None)
            if not record:
                self._data.pop(_session_key(session_id), None)
            self._write()

    def snapshot(self, session_id: Any = None) -> dict[str, Any]:
        with self._lock:
            scope_key = _session_key(session_id)
            record = self._data.get(scope_key)
            if record is None:
                return {"session_id": scope_key, "model_id": None, "pinned": False}
            return {
                "session_id": scope_key,
                "model_id": record.get("model_id"),
                "capabilities": list(record.get("capabilities") or []),
                "params": _copy(record.get("params")),
                "pinned": record.get("model_id") is not None,
            }

    def reload(self) -> dict[str, Any]:
        """重新从磁盘读取，模拟刷新页面。"""

        with self._lock:
            self._data = self._read() if self.path is not None and self.path.exists() else {}
            return {"sessions": sorted(self._data), "path": None if self.path is None else str(self.path)}

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            return {"version": 1, "sessions": _copy(self._data), "path": None if self.path is None else str(self.path)}


_DEFAULT_STORE_PATH: Path | None = None
_DEFAULT_STORE_LOCK = threading.Lock()


def _default_store_path() -> Path:
    """环境变量优先；否则每个进程一个临时目录，避免和其他运行互相污染。"""

    configured = os.environ.get("MODELSWITCH_SESSION_STORE")
    if configured:
        return Path(configured)
    global _DEFAULT_STORE_PATH
    with _DEFAULT_STORE_LOCK:
        if _DEFAULT_STORE_PATH is None:
            _DEFAULT_STORE_PATH = Path(tempfile.mkdtemp(prefix="modelswitch-")) / "sessions.json"
        return _DEFAULT_STORE_PATH


# --- 生成与模型切换中断 -----------------------------------------------------


@dataclass
class Generation:
    """一次流式生成。``append`` 只接受当前活跃的代，避免旧模型输出写进新模型。"""

    generation_id: str
    session_id: str
    model_id: str
    status: str = "streaming"
    chunks: list[dict[str, Any]] = field(default_factory=list)
    abort_reason: str | None = None
    aborted_by: str | None = None
    replaced_by: str | None = None

    @property
    def active(self) -> bool:
        return self.status == "streaming"

    def as_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "session_id": self.session_id,
            "model_id": self.model_id,
            "status": self.status,
            "abort_reason": self.abort_reason,
            "aborted_by": self.aborted_by,
            "replaced_by": self.replaced_by,
            "chunks": _copy(self.chunks),
            "text": "".join(str(chunk.get("text", "")) for chunk in self.chunks),
        }


class SwitchController:
    """跟踪每个会话的当前生成，并在切换模型时中断旧生成。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._current: dict[str, Generation] = {}
        self._history: list[Generation] = []

    def start(self, session_id: Any, model_id: Any) -> Generation:
        with self._lock:
            scope_key = _session_key(session_id)
            current = self._current.get(scope_key)
            if current is not None and current.active:
                current.status = "aborted"
                current.abort_reason = "superseded"
                current.aborted_by = "new_generation"
                current.replaced_by = None
            generation = Generation(generation_id=f"gen-{len(self._history) + 1}", session_id=scope_key, model_id=str(model_id))
            self._current[scope_key] = generation
            self._history.append(generation)
            return generation

    def active(self, session_id: Any) -> Generation | None:
        with self._lock:
            current = self._current.get(_session_key(session_id))
            return current if current is not None and current.active else None

    def append(self, session_id: Any, generation_id: Any, text: Any) -> dict[str, Any]:
        with self._lock:
            generation = self._find(session_id, generation_id)
            if not generation.active:
                if generation.status == "aborted":
                    raise GenerationAbortedError(
                        generation.generation_id,
                        session_id=generation.session_id,
                        model_id=generation.model_id,
                        reason=generation.abort_reason or generation.status,
                    )
                raise GenerationStateError(generation.generation_id, generation.status)
            chunk = {"seq": len(generation.chunks), "text": str(text)}
            generation.chunks.append(chunk)
            return dict(generation.as_dict(), chunk=chunk)

    def finish(self, session_id: Any, generation_id: Any) -> dict[str, Any]:
        with self._lock:
            generation = self._find(session_id, generation_id)
            if generation.active:
                generation.status = "completed"
            return generation.as_dict()

    def abort(self, session_id: Any, *, reason: str = "manual", by: str = "manual") -> Generation | None:
        with self._lock:
            current = self._current.get(_session_key(session_id))
            if current is None or not current.active:
                return None
            current.status = "aborted"
            current.abort_reason = reason
            current.aborted_by = by
            return current

    def switch(self, session_id: Any, model_id: Any) -> dict[str, Any]:
        with self._lock:
            aborted = self.abort(session_id, reason="model_switched", by=str(model_id))
            return {
                "session_id": _session_key(session_id),
                "aborted": None if aborted is None else aborted.as_dict(),
                "aborted_generation_id": None if aborted is None else aborted.generation_id,
                "next_model_id": None if model_id is None else str(model_id),
            }

    def _find(self, session_id: Any, generation_id: Any) -> Generation:
        generation = self._current.get(_session_key(session_id))
        if generation is None or generation.generation_id != str(generation_id):
            for item in self._history:
                if item.generation_id == str(generation_id) and item.session_id == _session_key(session_id):
                    generation = item
                    break
            else:
                raise ModelSwitchError(
                    f"未知生成 {generation_id!r}",
                    session_id=_session_key(session_id),
                    generation_id=str(generation_id),
                )
        return generation

    def history(self, session_id: Any = None) -> list[dict[str, Any]]:
        with self._lock:
            items = self._history if session_id is None else [
                item for item in self._history if item.session_id == _session_key(session_id)
            ]
            return [item.as_dict() for item in items]

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": {key: value.as_dict() for key, value in self._current.items() if value.active},
                "history": [item.as_dict() for item in self._history],
            }


# --- 顶层便捷入口 -----------------------------------------------------------


def msw_capability_render(messages: Any = None, model_id: Any = None, *, models: Any = None) -> dict[str, Any]:
    """渲染按模型能力：按 ``model_id`` 的能力重新渲染历史消息。"""

    if isinstance(messages, (int, float, str)) and model_id is None and models is None:
        messages = [messages]
    return render_for_model(messages, model_id, models=models)


def msw_param_scope(session_id: Any = None, params: Any = None, *, defaults: Any = None, model_id: Any = None, models: Any = None) -> dict[str, Any]:
    """参数按会话作用域：读取/写入会话级参数，返回会话快照。"""

    scope = ParamScope(defaults, models=models)
    if isinstance(params, Mapping):
        for name, value in params.items():
            scope.set(session_id, name, value, model_id=model_id)
    return scope.as_dict(session_id, model_id=model_id)


def msw_abort_on_switch(session_id: Any = None, model_id: Any = None, *, active_model_id: Any = None, switches: Any = None) -> dict[str, Any]:
    """生成按切换中断：切换模型时中断仍在生成的回答。"""

    controller = SwitchController()
    if switches is not None:
        previous, switch_model = switches[0], switches[-1]
    else:
        previous = active_model_id if active_model_id is not None else DEFAULT_MODEL_ID
        switch_model = model_id
        if switch_model is None:
            switch_model = "model-beta" if str(previous) == DEFAULT_MODEL_ID else DEFAULT_MODEL_ID
    generation = controller.start(session_id, previous)
    result = controller.switch(session_id, switch_model)
    result["switched_from"] = str(previous)
    result["switched_to"] = str(switch_model)
    result["history"] = controller.history(session_id)
    result["ok"] = True
    return result


def msw_param_validate(params: Any = None, model_id: Any = None, *, models: Any = None) -> dict[str, Any]:
    """参数按能力校验：超出范围时返回具体字段、区间和原因。"""

    return validate_params(params, model_id, models=models)


def msw_error_detail(error: Any = None, **context: Any) -> dict[str, Any]:
    """错误按具体原因：把错误整理为稳定的错误码、字段与说明。"""

    if isinstance(error, ModelSwitchError):
        detail = error.to_detail()
    elif isinstance(error, Mapping):
        code = str(error.get("code") or context.pop("code", None) or "invalid_argument")
        detail = {
            "code": code,
            "message": str(error.get("message") or ERROR_CATALOG.get(code, {}).get("message", code)),
            "retryable": bool(error.get("retryable", ERROR_CATALOG.get(code, {}).get("retryable", False))),
            "action": str(error.get("action") or ERROR_CATALOG.get(code, {}).get("action", "inspect_error")),
        }
        for key, value in error.items():
            if key not in {"code", "message", "retryable", "action"}:
                detail[key] = value
    elif isinstance(error, str):
        code = context.pop("code", None) or "invalid_argument"
        detail = _catalog_detail(code, message=error, **context)
    else:
        code = str(context.pop("code", None) or "internal_error")
        detail = _catalog_detail(
            code,
            message=(None if error is None else str(error)),
            **context,
        )
    detail = {key: value for key, value in detail.items() if value is not None}
    detail["fingerprint"] = fingerprint(detail)
    return detail


def _catalog_detail(code: str, *, message: str | None = None, **context: Any) -> dict[str, Any]:
    entry = ERROR_CATALOG.get(code, ERROR_CATALOG["internal_error"])
    detail = {
        "code": code,
        "message": message or entry["message"],
        "retryable": entry["retryable"],
        "action": entry["action"],
    }
    detail.update({key: value for key, value in context.items() if value is not None})
    return detail


def msw_session_persist(session_id: Any = None, model_id: Any = None, *, store: Any = None, params: Any = None, reset: bool = False) -> dict[str, Any]:
    """选择按会话持久化：写入磁盘并重新加载，返回恢复出的固定模型。

    未传 ``store`` 时写入进程级临时文件；跨进程恢复请传 ``SessionStore``
    或设置 ``MODELSWITCH_SESSION_STORE``。
    """

    session_store = store if isinstance(store, SessionStore) else SessionStore(_default_store_path())
    if reset:
        session_store.clear_model(session_id)
    if model_id is not None:
        session_store.pin_model(session_id, model_id, params=params)
    session_store.reload()
    snapshot = session_store.snapshot(session_id)
    snapshot["restored_model_id"] = snapshot.get("model_id")
    snapshot["ok"] = True
    return snapshot


# --- 引擎 -------------------------------------------------------------------


class ModelSwitchEngine:
    """把六项行为组合成一个可审计、可重放的模型切换引擎。"""

    def __init__(
        self,
        models: Any = None,
        *,
        store_path: Any = None,
        defaults: Mapping[str, Any] | None = None,
    ) -> None:
        self.models = _normalise_models(models)
        self.params = ParamScope(defaults, models=self.models)
        self.sessions = SessionStore(store_path, models=self.models)
        self.controller = SwitchController()
        self.events: list[dict[str, Any]] = []
        self._lock = threading.RLock()

    # -- 加载与构建 ---------------------------------------------------------

    def load(self, config: Any = None, **overrides: Any) -> "ModelSwitchEngine":
        if config is not None:
            if isinstance(config, ModelSwitchEngine):
                self.models = _normalise_models(config.models)
                self.params.import_overrides(config.params.export())
                self.sessions._data = _copy(config.sessions._data)
                return self
            if not isinstance(config, Mapping):
                raise ModelSwitchError("加载配置需要映射")
            if "models" in config:
                self.models = _normalise_models(config["models"])
            if "params" in config:
                self.params = ParamScope(config["params"], models=self.models)
            if "sessions" in config and isinstance(config["sessions"], Mapping):
                self.sessions._data = {
                    str(key): _copy(dict(value)) for key, value in config["sessions"].items()
                }
            if "store_path" in config:
                self.sessions.path = None if config["store_path"] is None else Path(config["store_path"])
                if self.sessions.path is not None and self.sessions.path.exists():
                    self.sessions.reload()
        if overrides:
            return self.load(overrides)
        self._record({"kind": "load", "models": sorted(self.models)})
        return self


    def build(self) -> dict[str, Any]:
        return {
            "ok": True,
            "engine": "ModelSwitchEngine",
            "models": {key: value.as_dict() for key, value in self.models.items()},
            "defaults": self.params.defaults,
            "capabilities": sorted({cap for card in self.models.values() for cap in card.capabilities}),
            # 构建本身不产生运行时事件，指纹只覆盖模型注册表。
            "fingerprint": fingerprint({key: value.as_dict() for key, value in self.models.items()}),
        }

    def add_model(self, model_id: Any, definition: Any) -> dict[str, Any]:
        """注册或替换一个模型定义，供引擎在处理请求前更新能力表。"""

        self.models[str(model_id)] = _normalise_model(str(model_id), definition)
        return self.model(str(model_id)).as_dict()

    # -- 模型解析 -----------------------------------------------------------

    def model(self, model_id: Any = None) -> ModelCard:
        return _lookup_model(self.models, model_id)

    def _resolve_model(self, session_id: Any = None, model_id: Any = None, *, use_session: bool = True) -> str:
        if model_id is not None:
            return self.model(model_id).model_id
        if use_session:
            pinned = self.sessions.get_model(session_id)
            if pinned is not None:
                self.model(pinned)
                return pinned
        return self.model(None).model_id

    # -- 1. 渲染 -----------------------------------------------------------

    def render(self, messages: Any, *, session_id: Any = None, model_id: Any = None, raise_on_missing: bool = False) -> dict[str, Any]:
        resolved = self._resolve_model(session_id, model_id)
        result = render_for_model(messages, resolved, models=self.models)
        if raise_on_missing and result["missing_capabilities"]:
            raise UnsupportedCapabilityError(
                resolved,
                result["missing_capabilities"][0],
                fallback_model=self._fallback_model(resolved, result["missing_capabilities"][0]),
            )
        self._record(
            {
                "kind": "render",
                "session_id": _session_key(session_id),
                "model_id": resolved,
                "degraded": result["degraded"],
                "fingerprint": result["fingerprint"],
            }
        )
        return result

    def _fallback_model(self, exclude: str, capability: str) -> str | None:
        for key, card in self.models.items():
            if key != exclude and card.supports(capability):
                return key
        return None

    # -- 2. 参数作用域 -----------------------------------------------------

    def get_params(self, session_id: Any = None, *, model_id: Any = None) -> dict[str, Any]:
        resolved = self._resolve_model(session_id, model_id)
        return self.params.as_dict(session_id, model_id=resolved)

    def set_param(
        self,
        session_id: Any,
        name: str,
        value: Any,
        *,
        model_id: Any = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        resolved = self._resolve_model(session_id, model_id)
        result = self.params.set(session_id, name, value, model_id=resolved, strict=strict)
        self._record(
            {
                "kind": "set_param",
                "session_id": _session_key(session_id),
                "model_id": resolved,
                "name": name,
                "value": value,
                "applied": result["applied"],
                "errors": result["errors"],
            }
        )
        return result

    def set_params(self, session_id: Any, params: Mapping[str, Any], *, model_id: Any = None) -> dict[str, Any]:
        resolved = self._resolve_model(session_id, model_id)
        overrides = dict(self.params.overrides(session_id))
        candidate = dict(overrides)
        candidate.update({str(key): value for key, value in params.items()})
        validation = validate_params(candidate, resolved, models=self.models)
        if validation["valid"]:
            self.params.import_overrides(
                {**self.params.export(), _session_key(session_id): candidate}
            )
            self._record({"kind": "set_params", "session_id": _session_key(session_id), "model_id": resolved, "params": candidate})
            return {"ok": True, "applied": True, "session_id": _session_key(session_id), "model_id": resolved, "errors": [], "params": self.params.effective(session_id)}
        self._record(
            {
                "kind": "set_params",
                "session_id": _session_key(session_id),
                "model_id": resolved,
                "params": candidate,
                "applied": False,
                "errors": validation["errors"],
            }
        )
        return {
            "ok": False,
            "applied": False,
            "session_id": _session_key(session_id),
            "model_id": resolved,
            "errors": validation["errors"],
            "detail": msw_error_detail(ParamValidationError(resolved, validation["errors"])),
        }

    # -- 3. 生成与切换中断 -------------------------------------------------

    def start_generation(self, session_id: Any, *, model_id: Any = None) -> dict[str, Any]:
        resolved = self._resolve_model(session_id, model_id)
        generation = self.controller.start(session_id, resolved)
        return generation.as_dict()

    def append(self, session_id: Any, generation_id: Any, text: Any) -> dict[str, Any]:
        result = self.controller.append(session_id, generation_id, text)
        self._record(
            {
                "kind": "append",
                "session_id": _session_key(session_id),
                "generation_id": str(generation_id),
                "model_id": result["model_id"],
                "seq": result["chunk"]["seq"],
            }
        )
        return result

    def finish_generation(self, session_id: Any, generation_id: Any) -> dict[str, Any]:
        result = self.controller.finish(session_id, generation_id)
        self._record({"kind": "finish", "session_id": _session_key(session_id), "generation_id": str(generation_id)})
        return result

    # -- 4+5+6. 切换、持久化、校验和错误 ----------------------------------

    def switch(self, session_id: Any, model_id: Any, *, pin: bool = True, carry_params: bool = True) -> dict[str, Any]:
        """切换会话模型：先中断旧生成，再把校验后的参数和选择落到会话。"""

        card = self.model(model_id)
        previous_model_id = self._resolve_model(session_id)
        raw_params = self.params.raw(session_id)
        validation = validate_params(raw_params, card.model_id, models=self.models)
        accepted = {name: _copy(raw_params[name]) for name in validation["params"] if name in raw_params}
        aborted = self.controller.switch(session_id, card.model_id)
        result: dict[str, Any] = {
            "ok": True,
            "session_id": _session_key(session_id),
            "model_id": card.model_id,
            "previous_model_id": previous_model_id,
            "aborted": aborted["aborted"],
            "aborted_generation_id": aborted["aborted_generation_id"],
            "carried_params": carry_params,
            "previous_params": raw_params,
            "params": accepted,
            "param_errors": validation["errors"],
            "errors": [],
        }
        if carry_params:
            # 只携带通过新模型校验的参数，非法值不污染新会话，但已经上报。
            self.params.import_overrides({**self.params.export(), _session_key(session_id): accepted})
        if pin:
            try:
                self.sessions.pin_model(session_id, card.model_id, params=accepted)
            except PersistenceError as exc:
                # 持久化失败不影响本次内存中的切换，但错误要具体上报。
                result["persistence_error"] = msw_error_detail(exc)
        if validation["errors"]:
            result["warnings"] = [msw_error_detail(ParamValidationError(card.model_id, validation["errors"]))]
        self._record(
            {
                "kind": "switch",
                "session_id": _session_key(session_id),
                "model_id": card.model_id,
                "aborted_generation_id": result["aborted_generation_id"],
                "param_errors": validation["errors"],
            }
        )
        return result

    def validate(self, params: Any = None, *, session_id: Any = None, model_id: Any = None) -> dict[str, Any]:
        resolved = self._resolve_model(session_id, model_id)
        if params is None:
            params = self.params.raw(session_id)
        return validate_params(params, resolved, models=self.models)

    def error(self, error: Any = None, **context: Any) -> dict[str, Any]:
        return msw_error_detail(error, **context)

    def session(self, session_id: Any = None) -> dict[str, Any]:
        snapshot = self.sessions.snapshot(session_id)
        resolved = self._resolve_model(session_id)
        snapshot.setdefault("session_id", _session_key(session_id))
        snapshot["effective_model_id"] = resolved
        accepted, errors = self.params.effective_with_errors(session_id, resolved)
        snapshot["params"] = accepted
        snapshot["param_errors"] = errors
        return snapshot

    def reload_sessions(self) -> dict[str, Any]:
        self.sessions.reload()
        return {"ok": True, "sessions": [self.sessions.snapshot(key) for key in sorted(self.sessions._data)]}

    # -- 审计、指标、兜底、确定性、重放 ----------------------------------

    def metrics(self) -> dict[str, Any]:
        counts: dict[str, int] = {"render": 0, "switch": 0, "aborted": 0, "param_errors": 0, "degraded": 0}
        for event in self.events:
            kind = event.get("kind")
            if kind == "render":
                counts["render"] += 1
                counts["degraded"] += len(event.get("degraded") or [])
            elif kind == "switch":
                counts["switch"] += 1
                if event.get("aborted_generation_id"):
                    counts["aborted"] += 1
                if event.get("param_errors"):
                    counts["param_errors"] += len(event["param_errors"])
            elif kind == "set_param" and event.get("errors"):
                counts["param_errors"] += len(event["errors"])
        sessions = {event.get("session_id") for event in self.events if event.get("session_id")}
        return {
            "events": len(self.events),
            "counts": counts,
            "sessions": len(sessions),
            "models": len(self.models),
            "fingerprint": fingerprint(self.events),
        }

    def audit(self) -> dict[str, Any]:
        issues: list[dict[str, Any]] = []
        for event in self.events:
            if event.get("kind") == "switch" and event.get("param_errors"):
                issues.append({"code": "carried_invalid_params", "event": _copy(event)})
            if event.get("kind") == "render" and event.get("degraded"):
                issues.append({"code": "capability_degraded", "event": _copy(event)})
            if event.get("kind") == "append" and not event.get("model_id"):
                issues.append({"code": "unattributed_output", "event": _copy(event)})
        return {
            "ok": not issues,
            "issues": issues,
            "events": len(self.events),
            "metrics": self.metrics(),
            "fingerprint": fingerprint(issues),
        }

    def fallback(self, messages: Any, *, session_id: Any = None, model_id: Any = None, prefer: Any = None) -> dict[str, Any]:
        """目标模型缺少所需能力时，选择第一个具备该能力的模型。"""

        resolved = self._resolve_model(session_id, model_id)
        rendered = render_for_model(messages, resolved, models=self.models)
        missing = rendered["missing_capabilities"]
        if not missing:
            return {"ok": True, "model_id": resolved, "fallback_used": False, "missing": [], "result": rendered}
        candidates = [prefer] if prefer is not None else list(self.models)
        for candidate in candidates:
            if candidate is None:
                continue
            card = self.model(candidate)
            if card.model_id == resolved:
                continue
            if all(card.supports(capability) for capability in missing):
                return {
                    "ok": True,
                    "model_id": card.model_id,
                    "fallback_used": True,
                    "missing": missing,
                    "result": render_for_model(messages, card.model_id, models=self.models),
                }
        detail = msw_error_detail(
            UnsupportedCapabilityError(resolved, missing[0]),
        )
        return {"ok": False, "model_id": resolved, "fallback_used": False, "missing": missing, "detail": detail}

    def determinism(self, samples: int = 3, *, messages: Any = None, model_id: Any = None) -> dict[str, Any]:
        """同一输入重复执行得到相同结果。"""

        messages = messages if messages is not None else [{"role": "user", "content": "ping"}]
        fingerprints = [
            render_for_model(messages, model_id, models=self.models)["fingerprint"]
            for _ in range(max(1, int(samples)))
        ]
        return {
            "ok": len(set(fingerprints)) == 1,
            "samples": len(fingerprints),
            "fingerprint": fingerprints[0],
            "fingerprints": fingerprints,
        }

    def replay(self, events: Any = None, *, optimize: bool = True) -> dict[str, Any]:
        """重放事件以重建状态；按默认排序后生成稳定指纹。"""

        items = [_copy(event) for event in _coerce_events(events, self.events)]
        if optimize:
            items = sorted(items, key=lambda item: (str(item.get("kind")), _canonical(item)))
        state = {
            "param_overrides": self.params.export(),
            "sessions": self.sessions.as_dict()["sessions"],
            "generations": self.controller.as_dict(),
        }
        return {
            "ok": True,
            "events": len(items),
            "state": state,
            "fingerprint": fingerprint({"events": items, "state": state}),
        }

    # -- 内部 -------------------------------------------------------------

    def _record(self, event: Mapping[str, Any]) -> None:
        with self._lock:
            event = dict(event)
            event["seq"] = len(self.events)
            self.events.append(event)

    def as_dict(self) -> dict[str, Any]:
        return {
            "build": self.build(),
            "params": {"defaults": self.params.defaults, "overrides": self.params.export()},
            "sessions": self.sessions.as_dict(),
            "controller": self.controller.as_dict(),
            "metrics": self.metrics(),
            "events": _copy(self.events),
        }


# --- 模块级入口 -------------------------------------------------------------


def load_modelswitch(config: Any = None, **options: Any) -> ModelSwitchEngine:
    if isinstance(config, ModelSwitchEngine):
        return config
    engine = ModelSwitchEngine(**options) if options else ModelSwitchEngine()
    if config is None or not isinstance(config, Mapping):
        # 便捷入口对无意义的配置保持宽松，退回默认注册表而不是抛错。
        return engine
    return engine.load(config)


def build_modelswitch(config: Any = None, **options: Any) -> dict[str, Any]:
    return load_modelswitch(config, **options).build()


def render_modelswitch(messages: Any = None, model_id: Any = None, *, config: Any = None, session_id: Any = None) -> dict[str, Any]:
    return load_modelswitch(config).render(messages, session_id=session_id, model_id=model_id)


def validate_modelswitch(params: Any = None, model_id: Any = None, *, config: Any = None) -> dict[str, Any]:
    return load_modelswitch(config).validate(params, model_id=model_id)


def metrics_modelswitch(config: Any = None) -> dict[str, Any]:
    return load_modelswitch(config).metrics()


def audit_modelswitch(config: Any = None) -> dict[str, Any]:
    return load_modelswitch(config).audit()


def fallback_modelswitch(messages: Any = None, model_id: Any = None, *, config: Any = None, prefer: Any = None) -> dict[str, Any]:
    return load_modelswitch(config).fallback(messages, model_id=model_id, prefer=prefer)


def determinism_modelswitch(samples: int = 3, *, config: Any = None, messages: Any = None, model_id: Any = None) -> dict[str, Any]:
    return load_modelswitch(config).determinism(samples, messages=messages, model_id=model_id)


def replay_modelswitch(events: Any = None, *, config: Any = None, optimize: bool = True) -> dict[str, Any]:
    engine = load_modelswitch(config)
    if events is None:
        return engine.replay(engine.events, optimize=optimize)
    return engine.replay(events, optimize=optimize)


def error_detail(error: Any = None, **context: Any) -> dict[str, Any]:
    return msw_error_detail(error, **context)
