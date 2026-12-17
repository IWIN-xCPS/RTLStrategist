"""Loopback OpenAI-compatible server for a local causal Planner model."""
from __future__ import annotations

import argparse
import json
import inspect
import math
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.meta_agent.sketch_planner import ADAPTATION_SYSTEM_PROMPT
from src.meta_agent.strategy_sketch import strategy_sketch_json_schema


def _sanitize_bool_enums(node):
    if isinstance(node, dict):
        enum_vals = node.get("enum")
        if isinstance(enum_vals, list) and enum_vals and all(isinstance(v, bool) for v in enum_vals):
            return {"type": "boolean"}
        return {k: _sanitize_bool_enums(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_sanitize_bool_enums(v) for v in node]
    return node


def _validate_completion_request(body: object, expected_model: str) -> dict:
    """Validate OpenAI chat-completion request fields and return normalized sampling parameters."""
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    if body.get("model") != expected_model:
        raise ValueError(f"expected model {expected_model}")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or not isinstance(msg.get("role"), str) or not msg["role"].strip():
            raise ValueError(f"messages[{idx}].role must be a non-empty string")
        if not isinstance(msg.get("content"), str):
            raise ValueError(f"messages[{idx}].content must be a string")

    raw_max_tokens = body.get("max_completion_tokens")
    if raw_max_tokens is None:
        raw_max_tokens = body.get("max_tokens")
    if raw_max_tokens is None:
        max_tokens = 768
    else:
        if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int):
            raise ValueError("max_tokens must be an integer")
        if raw_max_tokens < 1 or raw_max_tokens > 2048:
            raise ValueError("max_tokens must be between 1 and 2048")
        max_tokens = raw_max_tokens

    def _finite_float(name: str, default: float) -> float:
        raw = body.get(name)
        if raw is None:
            return default
        if isinstance(raw, bool):
            raise ValueError(f"{name} must be numeric")
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be numeric") from exc
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
        return val

    temperature = _finite_float("temperature", 0.0)
    if temperature < 0.0:
        raise ValueError("temperature must be non-negative")
    top_p = _finite_float("top_p", 0.95)
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    repetition_penalty = _finite_float("repetition_penalty", 1.0)
    if repetition_penalty <= 0.0:
        raise ValueError("repetition_penalty must be positive")

    raw_seed = body.get("seed")
    if raw_seed is None:
        seed = None
    else:
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise ValueError("seed must be an integer")
        seed = raw_seed

    return {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "seed": seed,
    }


def _response_schema(messages: list[dict]) -> dict:
    schema = _sanitize_bool_enums(strategy_sketch_json_schema())
    if not any(
        m.get("role") == "system" and ADAPTATION_SYSTEM_PROMPT in str(m.get("content") or "")
        for m in messages
    ):
        return schema
    # A revision is a sparse update applied to the incumbent, using the same
    # field types and bounds as an initial sketch. Its version is immutable.
    del schema["properties"]["schema_version"]
    schema.pop("required")
    schema["minProperties"] = 1
    for field in schema["properties"].values():
        if field.get("type") == "object":
            field.pop("required")
            field["minProperties"] = 1
    return {
        "type": "object", "properties": {"strategy_delta": schema},
        "required": ["strategy_delta"], "additionalProperties": False,
    }


def _is_hf_repo_shorthand(spec: str) -> bool:
    s = str(spec or "").strip()
    if not s or s.startswith((".", "/", "\\")) or "://" in s:
        return False
    if len(s) >= 2 and s[1] == ":":
        return False
    parts = [p for p in s.split("/") if p]
    return len(parts) >= 2 and not Path(s).exists()


def _resolve_model_target(
    model_path: str,
    subfolder: str | None = None,
    *,
    local_files_only: bool = True,
) -> tuple[str, str | None]:
    """Normalize local multi-variant folders or Hugging Face repo/subfolder specs."""
    raw = str(model_path or "").strip()
    sub = str(subfolder).strip("/") if subfolder else None
    p = Path(raw)
    if p.exists():
        if sub is None and p.is_dir() and not (p / "config.json").is_file():
            for candidate in ("4B", "3B"):
                if (p / candidate / "config.json").is_file():
                    return raw, candidate
        return raw, sub

    if sub is None and _is_hf_repo_shorthand(raw):
        parts = [part for part in raw.split("/") if part]
        if len(parts) >= 3:
            repo_id = f"{parts[0]}/{parts[1]}"
            tail = parts[2:]
            if len(tail) >= 3 and tail[0] == "tree":
                tail = tail[2:]
            inferred = "/".join(tail).strip("/")
            if inferred:
                return repo_id, inferred
        if len(parts) == 2 and not local_files_only:
            try:
                from huggingface_hub import HfApi

                repo_files = set(HfApi().list_repo_files(raw, repo_type="model"))
                if "config.json" not in repo_files:
                    for candidate in ("4B", "3B"):
                        if f"{candidate}/config.json" in repo_files:
                            return raw, candidate
            except Exception:
                pass
    return raw, sub


def _is_standalone_model_target(
    target: str,
    subfolder: str | None = None,
    *,
    local_files_only: bool = True,
) -> bool:
    """Return True if target holds a standalone causal model rather than a PEFT adapter."""
    p = Path(target)
    if p.exists():
        base = (p / subfolder) if subfolder else p
        return (base / "config.json").is_file() and not (base / "adapter_config.json").is_file()
    if not local_files_only and _is_hf_repo_shorthand(target):
        try:
            from huggingface_hub import HfApi

            repo_files = set(HfApi().list_repo_files(target, repo_type="model"))
            prefix = f"{subfolder}/" if subfolder else ""
            return f"{prefix}config.json" in repo_files and f"{prefix}adapter_config.json" not in repo_files
        except Exception:
            return False
    return False


def _from_pretrained_kwargs(
    *,
    local_files_only: bool,
    trust_remote_code: bool,
    subfolder: str | None = None,
    torch_dtype=None,
) -> dict:
    kwargs: dict = {
        "local_files_only": local_files_only,
        "trust_remote_code": trust_remote_code,
    }
    if subfolder:
        kwargs["subfolder"] = subfolder
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype
    return kwargs


def _load_causal_model(
    model_path: str,
    adapter_path: str | None = None,
    *,
    subfolder: str | None = None,
    device: str = "cuda",
    cpu_threads: int = 24,
    local_files_only: bool = True,
    adapter_local_files_only: bool | None = None,
    trust_remote_code: bool = False,
):
    """Load a base causal model and optionally wrap it with a PEFT adapter."""
    import torch
    from transformers import AutoModelForCausalLM

    if device == "cpu":
        torch.set_num_threads(max(1, int(cpu_threads)))
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    load_target = model_path
    load_subfolder = subfolder
    load_local = local_files_only
    peft_adapter = str(adapter_path).strip() if adapter_path else ""
    if peft_adapter.lower() == "none":
        peft_adapter = ""

    if peft_adapter:
        adapter_local = local_files_only if adapter_local_files_only is None else adapter_local_files_only
        resolved_adapter, adapter_sub = _resolve_model_target(
            peft_adapter,
            None,
            local_files_only=adapter_local,
        )
        if _is_standalone_model_target(resolved_adapter, adapter_sub, local_files_only=adapter_local):
            load_target = resolved_adapter
            load_subfolder = adapter_sub
            load_local = adapter_local
            peft_adapter = ""

    model = AutoModelForCausalLM.from_pretrained(
        load_target,
        **_from_pretrained_kwargs(
            local_files_only=load_local,
            trust_remote_code=trust_remote_code,
            subfolder=load_subfolder,
            torch_dtype=dtype,
        ),
    )
    if peft_adapter:
        from peft import PeftModel

        adapter_local = local_files_only if adapter_local_files_only is None else adapter_local_files_only
        model = PeftModel.from_pretrained(
            model,
            peft_adapter,
            local_files_only=adapter_local,
        )
        if device == "cpu" and hasattr(model, "merge_and_unload"):
            model = model.merge_and_unload()
    return (model.cuda() if device == "cuda" else model.to(device)).eval()


def _tokenizer_data(tokenizer):
    try:
        from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data

        return build_token_enforcer_tokenizer_data(tokenizer)
    except Exception:
        pass

    from lmformatenforcer.tokenenforcer import TokenEnforcerTokenizerData

    token_0 = tokenizer.encode("0")[-1]
    regular_tokens = []
    vocab_size = len(tokenizer)
    for token_idx in range(vocab_size):
        if token_idx in tokenizer.all_special_ids:
            continue
        decoded_after_0 = tokenizer.decode([token_0, token_idx])[1:]
        decoded_regular = tokenizer.decode([token_idx])
        regular_tokens.append((
            token_idx,
            decoded_after_0,
            len(decoded_after_0) > len(decoded_regular),
        ))

    def decode(tokens: list[int]) -> str:
        return tokenizer.decode(tokens).rstrip("\ufffd")

    sig = inspect.signature(TokenEnforcerTokenizerData.__init__)
    if len(sig.parameters) >= 6:
        return TokenEnforcerTokenizerData(
            regular_tokens, decode, tokenizer.eos_token_id, False, vocab_size,
        )
    return TokenEnforcerTokenizerData(
        regular_tokens, decode, tokenizer.eos_token_id,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--subfolder", default=None, help="optional model repository subfolder (e.g. 4B or 3B)")
    ap.add_argument("--adapter-path")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--cpu-threads", type=int, default=24)
    ap.add_argument(
        "--local-files-only",
        action="store_true",
        help="disallow downloading HuggingFace weights if --model-path is not a local directory",
    )
    ap.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="allow custom Python code only for a reviewed model revision",
    )
    args = ap.parse_args()

    from fastapi import FastAPI, HTTPException
    from lmformatenforcer.jsonschemaparser import JsonSchemaParser
    from lmformatenforcer.tokenenforcer import TokenEnforcer
    import torch
    from transformers import AutoTokenizer
    import uvicorn

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model_local_only = bool(args.local_files_only or Path(args.model_path).exists())
    adapter_arg = str(args.adapter_path).strip() if args.adapter_path else ""
    if adapter_arg.lower() == "none":
        adapter_arg = ""
    adapter_local_only = bool(args.local_files_only or (adapter_arg and Path(adapter_arg).exists()))

    resolved_model_path, resolved_subfolder = _resolve_model_target(
        args.model_path,
        args.subfolder,
        local_files_only=model_local_only,
    )
    tokenizer_target, tokenizer_subfolder = resolved_model_path, resolved_subfolder
    tokenizer_local_only = model_local_only
    if adapter_arg:
        resolved_adapter, adapter_sub = _resolve_model_target(
            adapter_arg,
            None,
            local_files_only=adapter_local_only,
        )
        if _is_standalone_model_target(resolved_adapter, adapter_sub, local_files_only=adapter_local_only):
            tokenizer_target, tokenizer_subfolder = resolved_adapter, adapter_sub
            tokenizer_local_only = adapter_local_only

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_target,
        **_from_pretrained_kwargs(
            local_files_only=tokenizer_local_only,
            trust_remote_code=args.trust_remote_code,
            subfolder=tokenizer_subfolder,
        ),
    )
    model = _load_causal_model(
        resolved_model_path,
        adapter_arg or None,
        subfolder=resolved_subfolder,
        device=device,
        cpu_threads=args.cpu_threads,
        local_files_only=model_local_only,
        adapter_local_files_only=adapter_local_only,
        trust_remote_code=args.trust_remote_code,
    )
    tokenizer_data = _tokenizer_data(tokenizer)
    generate_lock = threading.Lock()

    app = FastAPI()

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": args.model_id, "object": "model"}]}

    @app.post("/v1/chat/completions")
    def completions(body: dict):
        try:
            validated = _validate_completion_request(body, args.model_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        messages = validated["messages"]
        schema = _response_schema(messages)
        # TokenEnforcer caches generated prefixes. Scope the cache to this request.
        token_enforcer = TokenEnforcer(tokenizer_data, JsonSchemaParser(schema))

        def allowed_tokens(batch_id: int, sent: torch.Tensor) -> list[int]:
            allowed = token_enforcer.get_allowed_tokens(sent.tolist())
            return list(getattr(allowed, "allowed_tokens", allowed))

        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        max_tokens = validated["max_tokens"]
        temperature = validated["temperature"]
        generation = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": tokenizer.eos_token_id,
            "repetition_penalty": validated["repetition_penalty"],
            "use_cache": True,
            "prefix_allowed_tokens_fn": allowed_tokens,
        }
        if temperature > 0:
            generation.update(temperature=temperature, top_p=validated["top_p"])
        seed = validated["seed"]
        with generate_lock:
            device_inputs = {k: v.to(device) for k, v in inputs.items()}
            if seed is not None:
                torch.manual_seed(seed)
                if device == "cuda" and torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            with torch.inference_mode():
                generated = model.generate(**device_inputs, **generation)[0, prompt_tokens:]
        raw = tokenizer.decode(generated, skip_special_tokens=True).strip()
        reasoning, marker, content = raw.partition("</think>")
        text = content.strip() if marker else raw
        gen_len = int(generated.shape[-1])
        eos_id = tokenizer.eos_token_id
        hit_limit = gen_len >= max_tokens and (
            gen_len == 0 or eos_id is None or int(generated[-1].item()) != int(eos_id)
        )
        finish_reason = "length" if hit_limit else "stop"
        # Some enforcer versions do not implement minProperties. Preserve
        # token usage while signalling an invalid response to the client.
        if not hit_limit:
            try:
                parsed = json.loads(text)
                if "strategy_delta" in schema["properties"]:
                    from src.train.strategy_data import normalize_adaptation_decision
                    normalize_adaptation_decision(parsed, strict=True)
                else:
                    from src.meta_agent.strategy_sketch import validate_strategy_sketch
                    validate_strategy_sketch(parsed)
            except (TypeError, ValueError):
                text = ""
                finish_reason = "invalid_schema"
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": args.model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": gen_len, "total_tokens": prompt_tokens + gen_len},
        }

    uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
