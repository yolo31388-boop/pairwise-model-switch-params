import pytest
import ai.modelswitch as mod

CASES = [
    ("msw_capability_render", (1,)),
    ("msw_param_scope", (1,)),
    ("msw_abort_on_switch", (1,)),
    ("msw_session_persist", (1,)),
    ("msw_param_validate", (1,)),
    ("msw_error_detail", (1,)),
    ("load_modelswitch", (1,)),
    ("build_modelswitch", (1,)),
    ("render_modelswitch", (1,)),
    ("validate_modelswitch", (1,)),
    ("metrics_modelswitch", (1,)),
    ("audit_modelswitch", (1,)),
    ("fallback_modelswitch", (1,)),
    ("determinism_modelswitch", (1,)),
    ("replay_modelswitch", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
