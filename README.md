# pairwise-model-switch-params

## 领域

应用开发

## 主题

模型切换与参数作用域

## 说明

渲染按模型能力、参数按会话作用域、生成按切换中断。

## 目录

- `ai/__init__.py`
- `ai/modelswitch.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_modelswitch.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
