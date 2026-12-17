from __future__ import annotations

import builtins
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "serve_planner.py"


class _FakeModel:
    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self.events = events
        self.merge_and_unload = Mock(name=f"{name}.merge_and_unload")
        self.save_pretrained = Mock(name=f"{name}.save_pretrained")

    def cuda(self):
        self.events.append(f"{self.name}.cuda")
        return self

    def eval(self):
        self.events.append(f"{self.name}.eval")
        return self


def _load_serve_planner(monkeypatch):
    """Import the server with lightweight stand-ins for model/server dependencies."""
    fake_torch = ModuleType("torch")
    fake_torch.bfloat16 = object()

    model_loader = Mock(name="AutoModelForCausalLM.from_pretrained")
    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoModelForCausalLM = SimpleNamespace(from_pretrained=model_loader)
    fake_transformers.AutoTokenizer = SimpleNamespace(from_pretrained=Mock())

    fake_fastapi = ModuleType("fastapi")
    fake_fastapi.FastAPI = type("FastAPI", (), {})
    fake_fastapi.HTTPException = type("HTTPException", (Exception,), {})

    fake_lmformatenforcer = ModuleType("lmformatenforcer")
    fake_jsonschema = ModuleType("lmformatenforcer.jsonschemaparser")
    fake_jsonschema.JsonSchemaParser = type("JsonSchemaParser", (), {})
    fake_tokenenforcer = ModuleType("lmformatenforcer.tokenenforcer")
    fake_tokenenforcer.TokenEnforcer = type("TokenEnforcer", (), {})
    fake_tokenenforcer.TokenEnforcerTokenizerData = type("TokenEnforcerTokenizerData", (), {})
    fake_lmformatenforcer.jsonschemaparser = fake_jsonschema
    fake_lmformatenforcer.tokenenforcer = fake_tokenenforcer

    fake_uvicorn = ModuleType("uvicorn")
    fake_uvicorn.run = Mock()

    for name, module in {
        "torch": fake_torch,
        "transformers": fake_transformers,
        "fastapi": fake_fastapi,
        "lmformatenforcer": fake_lmformatenforcer,
        "lmformatenforcer.jsonschemaparser": fake_jsonschema,
        "lmformatenforcer.tokenenforcer": fake_tokenenforcer,
        "uvicorn": fake_uvicorn,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location("_serve_planner_adapter_test", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    previous_sys_path = sys.path[:]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = previous_sys_path
    return module, model_loader


def test_load_causal_model_without_adapter_skips_peft(monkeypatch) -> None:
    module, model_loader = _load_serve_planner(monkeypatch)
    events: list[str] = []
    base_model = _FakeModel("base", events)
    model_loader.return_value = base_model

    real_import = builtins.__import__

    def reject_peft_import(name, *args, **kwargs):
        if name == "peft" or name.startswith("peft."):
            raise AssertionError("peft must not be imported without an adapter")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_peft_import)

    loaded = module._load_causal_model("/base", None)

    assert loaded is base_model
    model_loader.assert_called_once_with(
        "/base",
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=sys.modules["torch"].bfloat16,
    )
    assert events == ["base.cuda", "base.eval"]
    base_model.merge_and_unload.assert_not_called()
    base_model.save_pretrained.assert_not_called()


def test_load_causal_model_with_adapter_wraps_before_cuda_eval(monkeypatch) -> None:
    module, model_loader = _load_serve_planner(monkeypatch)
    events: list[str] = []
    base_model = _FakeModel("base", events)
    adapted_model = _FakeModel("adapted", events)
    model_loader.return_value = base_model

    adapter_loader = Mock(name="PeftModel.from_pretrained", return_value=adapted_model)
    fake_peft = ModuleType("peft")
    fake_peft.PeftModel = SimpleNamespace(from_pretrained=adapter_loader)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    loaded = module._load_causal_model("/base", "/adapter")

    assert loaded is adapted_model
    model_loader.assert_called_once_with(
        "/base",
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=sys.modules["torch"].bfloat16,
    )
    adapter_loader.assert_called_once_with(base_model, "/adapter", local_files_only=True)
    assert events == ["adapted.cuda", "adapted.eval"]
    for model in (base_model, adapted_model):
        model.merge_and_unload.assert_not_called()
        model.save_pretrained.assert_not_called()


def test_resolve_model_target_and_subfolder_compatibility(monkeypatch, tmp_path) -> None:
    module, model_loader = _load_serve_planner(monkeypatch)
    assert module._resolve_model_target("Frostyyume/RTLStrategist-Planner/4B") == (
        "Frostyyume/RTLStrategist-Planner",
        "4B",
    )
    assert module._resolve_model_target("Frostyyume/RTLStrategist-Planner/tree/main/3B") == (
        "Frostyyume/RTLStrategist-Planner",
        "3B",
    )

    local_root = tmp_path / "RTLStrategist-Planner"
    (local_root / "4B").mkdir(parents=True)
    (local_root / "4B" / "config.json").write_text("{}", encoding="utf-8")
    assert module._resolve_model_target(str(local_root)) == (str(local_root), "4B")

    events: list[str] = []
    merged_model = _FakeModel("merged", events)
    model_loader.return_value = merged_model

    real_import = builtins.__import__

    def reject_peft_import(name, *args, **kwargs):
        if name == "peft" or name.startswith("peft."):
            raise AssertionError("peft must not be imported for standalone checkpoints")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_peft_import)

    loaded = module._load_causal_model("/base", str(local_root / "4B"))
    assert loaded is merged_model
    model_loader.assert_called_once_with(
        str(local_root / "4B"),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=sys.modules["torch"].bfloat16,
    )
    assert events == ["merged.cuda", "merged.eval"]

    model_loader.reset_mock()
    events.clear()
    loaded_sub = module._load_causal_model(str(local_root), None, subfolder="4B")
    assert loaded_sub is merged_model
    model_loader.assert_called_once_with(
        str(local_root),
        local_files_only=True,
        trust_remote_code=False,
        subfolder="4B",
        torch_dtype=sys.modules["torch"].bfloat16,
    )
