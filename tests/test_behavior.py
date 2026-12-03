"""六项行为的行为级测试。"""

from __future__ import annotations

import json

import pytest

import ai.modelswitch as mod


MODELS = {
    "rich": {
        "capabilities": ["tools", "vision", "thinking"],
        "param_limits": {
            "temperature": {"min": 0.0, "max": 1.5, "kind": "number"},
            "max_tokens": {"min": 1, "max": 8192, "kind": "integer"},
        },
    },
    "plain": {
        "capabilities": [],
        "param_limits": {
            "temperature": {"min": 0.0, "max": 0.5, "kind": "number"},
            "max_tokens": {"min": 1, "max": 512, "kind": "integer"},
        },
    },
    "vision": {
        "capabilities": ["vision"],
        "param_limits": {
            "temperature": {"min": 0.0, "max": 1.0, "kind": "number"},
            "max_tokens": {"min": 1, "max": 4096, "kind": "integer"},
        },
    },
}

HISTORY = [
    {"role": "user", "content": "看图并调用工具"},
    {
        "role": "assistant",
        "content": [
            {"type": "image", "source": "data:image/png;base64,xxx", "text": "截图"},
            {"type": "tool_call", "name": "search", "arguments": {"q": "weather"}},
        ],
    },
    {
        "role": "user",
        "content": [{"type": "tool_result", "name": "search", "content": "晴"}],
    },
]


def test_render_keeps_supported_blocks_and_degrades_unsupported():
    rich = mod.render_for_model(HISTORY, "rich", models=MODELS)
    assert rich["missing_capabilities"] == []
    assert rich["degraded"] == []
    assert rich["messages"][1]["content"][0]["type"] == "image"
    assert rich["messages"][1]["content"][1]["type"] == "tool_call"

    plain = mod.render_for_model(HISTORY, "plain", models=MODELS)
    assert plain["missing_capabilities"] == ["tools", "vision"]
    assert all(
        block["type"] == "text"
        for message in plain["messages"]
        for block in message["content"]
    )
    # 每个降级块都有记录，并保留原始类型
    assert len(plain["degraded"]) == 3
    assert [item["from_type"] for item in plain["degraded"]] == [
        "image",
        "tool_call",
        "tool_result",
    ]
    assert plain["degraded"][1]["capability"] == "tools"
    # 工具调用不会静默变成裸参数：文本里仍可读
    assert "search" in plain["messages"][1]["content"][1]["text"]


def test_render_is_paragraph_free_and_model_scoped():
    images_only = mod.render_for_model(HISTORY, "vision", models=MODELS)
    assert images_only["missing_capabilities"] == ["tools"]
    assert images_only["messages"][1]["content"][0]["type"] == "image"
    assert images_only["messages"][1]["content"][1]["type"] == "text"


def test_params_are_scoped_per_session():
    engine = mod.ModelSwitchEngine(MODELS)
    before = engine.get_params("s1")
    engine.set_param("s1", "temperature", 0.3)
    after_s1 = engine.get_params("s1")
    assert after_s1["params"]["temperature"] == 0.3
    # 另一会话不受影响
    assert engine.get_params("s2")["params"]["temperature"] == before["params"]["temperature"]
    # 全局默认值本身不被修改
    assert engine.get_params("s3")["defaults"]["temperature"] == mod.GLOBAL_DEFAULTS["temperature"]


def test_param_scope_set_bulk_and_defaults_isolated():
    first = mod.msw_param_scope("new-session", {"temperature": 0.1})
    assert first["params"]["temperature"] == 0.1
    second = mod.msw_param_scope("other-session")
    assert second["params"]["temperature"] == mod.GLOBAL_DEFAULTS["temperature"]
    assert second["defaults"]["temperature"] == mod.GLOBAL_DEFAULTS["temperature"]


def test_switch_aborts_in_flight_generation_and_keeps_attribution():
    engine = mod.ModelSwitchEngine(MODELS)
    generation = engine.start_generation("s1", model_id="rich")
    first = engine.append("s1", generation["generation_id"], "旧模型输出")
    assert first["model_id"] == "rich"

    switched = engine.switch("s1", "plain")
    assert switched["aborted_generation_id"] == generation["generation_id"]

    with pytest.raises(mod.GenerationAbortedError) as excinfo:
        engine.append("s1", generation["generation_id"], "切走后仍想写")
    detail = excinfo.value.to_detail()
    assert detail["code"] == "generation_aborted"
    assert detail["model_id"] == "rich"


def test_switch_starts_new_generation_under_new_model():
    engine = mod.ModelSwitchEngine(MODELS)
    old = engine.start_generation("s1", model_id="rich")
    engine.append("s1", old["generation_id"], "旧模型输出")
    engine.switch("s1", "plain")
    new = engine.start_generation("s1")
    assert new["model_id"] == "plain"
    result = engine.append("s1", new["generation_id"], "新模型输出")
    assert result["model_id"] == "plain"
    # 旧生成保留在历史里，标注中断原因
    history = engine.controller.history("s1")
    assert history[0]["status"] == "aborted"
    assert history[0]["abort_reason"] == "model_switched"
    assert history[0]["text"] == "旧模型输出"


def test_session_model_persisted_across_reload(tmp_path):
    path = tmp_path / "sessions.json"
    engine = mod.ModelSwitchEngine(MODELS, store_path=path)
    engine.switch("s1", "vision")
    assert engine.session("s1")["model_id"] == "vision"
    # 新建引擎模拟刷新页面
    reloaded = mod.ModelSwitchEngine(MODELS, store_path=path)
    assert reloaded.session("s1")["model_id"] == "vision"
    assert reloaded.session("s1")["pinned"] is True
    # 会话的真实渲染使用固定模型
    assert reloaded.render(HISTORY, session_id="s1")["model_id"] == "vision"


def test_session_persist_entrypoint_roundtrip(tmp_path):
    store = mod.SessionStore(tmp_path / "s.json", models=MODELS)
    result = mod.msw_session_persist("s9", "plain", store=store)
    assert result["restored_model_id"] == "plain"
    assert mod.SessionStore(tmp_path / "s.json", models=MODELS).snapshot("s9")["model_id"] == "plain"


def test_param_validation_reports_field_and_range():
    result = mod.validate_params({"temperature": 9.0, "max_tokens": 0}, "plain", models=MODELS)
    assert result["valid"] is False
    codes = {error["field"]: error for error in result["errors"]}
    assert codes["temperature"]["code"] == "out_of_range"
    assert codes["temperature"]["allowed"] == {"min": 0.0, "max": 0.5, "kind": "number"}
    assert codes["max_tokens"]["code"] == "out_of_range"
    assert codes["max_tokens"]["allowed"]["max"] == 512


def test_param_validation_rejects_unknown_and_wrong_type():
    result = mod.validate_params({"top_p": 0.9, "max_tokens": 1.5}, "rich", models=MODELS)
    assert result["valid"] is False
    generated = {error["field"]: error["code"] for error in result["errors"]}
    assert generated["top_p"] == "unknown_param"
    assert generated["max_tokens"] == "invalid_type"


def test_switch_returns_param_errors_instead_of_generic_failure():
    engine = mod.ModelSwitchEngine(MODELS)
    engine.set_param("s1", "temperature", 1.4, model_id="rich")
    result = engine.switch("s1", "plain")
    assert result["ok"] is True
    assert result["param_errors"]
    assert result["param_errors"][0]["field"] == "temperature"
    assert "temperature" in result["param_errors"][0]["message"]


def test_set_param_strict_raises_typed_error():
    engine = mod.ModelSwitchEngine(MODELS)
    with pytest.raises(mod.ParamValidationError) as excinfo:
        engine.set_param("s1", "max_tokens", 9000, model_id="plain")
    detail = excinfo.value.to_detail()
    assert detail["code"] == "param_validation_failed"
    assert detail["fields"] == ["max_tokens"]


def test_error_detail_maps_specific_reasons():
    unsupported = mod.msw_error_detail(
        mod.UnsupportedCapabilityError("plain", "vision", fallback_model="rich")
    )
    assert unsupported["code"] == "unsupported_capability"
    assert unsupported["capability"] == "vision"
    assert unsupported["fallback_model"] == "rich"
    assert unsupported["action"] == "switch_model_or_degrade"

    unknown = mod.msw_error_detail(mod.UnknownModelError("nope", ["rich"]))
    assert unknown["code"] == "unknown_model"
    assert unknown["available"] == ["rich"]

    generic = mod.msw_error_detail("timeout", code="persistence_failed", path="/tmp/x")
    assert generic["retryable"] is True
    assert generic["path"] == "/tmp/x"


def test_render_can_raise_typed_error_when_required():
    engine = mod.ModelSwitchEngine(MODELS)
    with pytest.raises(mod.UnsupportedCapabilityError) as excinfo:
        engine.render(HISTORY, model_id="plain", raise_on_missing=True)
    detail = excinfo.value.to_detail()
    assert detail["fallback_model"] == "rich"


def test_fallback_selects_capable_model():
    result = mod.ModelSwitchEngine(MODELS).fallback(HISTORY, model_id="plain")
    assert result["ok"] is True
    assert result["fallback_used"] is True
    assert result["model_id"] == "rich"
    assert result["missing"] == ["tools", "vision"]


def test_metrics_and_audit_are_stable():
    engine = mod.ModelSwitchEngine(MODELS)
    engine.render(HISTORY, model_id="plain")
    engine.start_generation("s1", model_id="rich")
    engine.switch("s1", "plain")
    metrics = engine.metrics()
    assert metrics["counts"]["render"] == 1
    assert metrics["counts"]["degraded"] == 3
    assert metrics["counts"]["switch"] == 1
    assert metrics["counts"]["aborted"] == 1
    audit = engine.audit()
    assert audit["metrics"] == metrics
    assert isinstance(audit["fingerprint"], str)


def test_determinism_and_replay():
    engine = mod.ModelSwitchEngine(MODELS)
    assert engine.determinism(3, messages=HISTORY, model_id="plain")["ok"] is True
    replay = engine.replay()
    assert replay["ok"] is True
    assert isinstance(replay["fingerprint"], str)
    # 重放同一事件序列得到同一指纹
    again = engine.replay(engine.events)
    assert json.dumps(replay["fingerprint"]) == json.dumps(again["fingerprint"])


def test_build_and_load_entrypoints():
    built = mod.build_modelswitch({"models": MODELS, "params": {"temperature": 0.2}})
    assert built["models"]["rich"]["capabilities"]
    assert set(built["capabilities"]) == {"tools", "vision", "thinking"}
    loaded = mod.load_modelswitch({"models": MODELS})
    assert loaded.model("plain").supports("vision") is False


def test_unknown_model_is_specific_error():
    engine = mod.ModelSwitchEngine(MODELS)
    with pytest.raises(mod.UnknownModelError) as excinfo:
        engine.model("missing")
    assert excinfo.value.to_detail()["available"] == ["plain", "rich", "vision"]
