"""
vLLM singleton wrapper for pseudo-dual-LLM inference.
One local model instance, two roles differentiated by system prompt.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime

_LLM = None
_TOKENIZER = None
_SAMPLING_PARAMS = None
_LOGGED_PROMPT_SAMPLE_KEYS = set()
_LOGGED_PROMPT_SAMPLE_COUNTS = {}


def _get_attr(obj, name):
    try:
        return getattr(obj, name)
    except AttributeError:
        return None


def _resolve_tokenizer(llm):
    if hasattr(llm, "get_tokenizer"):
        tokenizer = llm.get_tokenizer()
        if tokenizer is not None:
            return tokenizer

    engine = _get_attr(llm, "llm_engine")
    engine_tokenizer = _get_attr(engine, "tokenizer") if engine is not None else None
    if engine_tokenizer is None:
        raise AttributeError("Unable to locate tokenizer from vLLM engine")

    for attr in ("tokenizer", "_tokenizer"):
        tokenizer = _get_attr(engine_tokenizer, attr)
        if tokenizer is not None:
            return tokenizer

    return engine_tokenizer


def _stop_token_ids(tokenizer):
    stop_ids = []
    eos_token_id = _get_attr(tokenizer, "eos_token_id")
    if eos_token_id is not None:
        if isinstance(eos_token_id, (list, tuple)):
            stop_ids.extend(int(t) for t in eos_token_id if t is not None)
        else:
            stop_ids.append(int(eos_token_id))

    convert = _get_attr(tokenizer, "convert_tokens_to_ids")
    if convert is not None:
        eot_id = convert("<|eot_id|>")
        unk_token_id = _get_attr(tokenizer, "unk_token_id")
        if eot_id is not None and eot_id != unk_token_id:
            stop_ids.append(int(eot_id))

    return sorted(set(stop_ids))


def _prompt_type(system_prompt: str) -> str:
    text = system_prompt.lower()
    if "traffic flow predictor" in text or "predicted_queue" in text:
        return "herald"
    if "traffic signal controller" in text or "<signal>" in text:
        return "controller"
    digest = hashlib.sha1(system_prompt.encode("utf-8")).hexdigest()[:12]
    return f"prompt_{digest}"


def _prompt_sample_path():
    override = os.environ.get("LLM_PROMPT_SAMPLE_PATH")
    if override:
        directory = os.path.dirname(override)
        if directory:
            os.makedirs(directory, exist_ok=True)
        return override

    try:
        from common.registry import Registry
        logger_path = Registry.mapping.get("logger_mapping", {}).get("path", None)
        root = getattr(logger_path, "path", None)
    except Exception:
        root = None
    if not root:
        root = os.path.join("data", "output_data", "llm_prompt_samples")
    metrics_dir = os.path.join(root, "Metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    return os.path.join(metrics_dir, "LLM_PROMPT_SAMPLES.jsonl")


def _prompt_sample_limit() -> int:
    try:
        return max(1, int(os.environ.get("LLM_PROMPT_SAMPLE_MAX_PER_TYPE", "4")))
    except ValueError:
        return 4


def _has_positive(patterns: list[str], text: str) -> bool:
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            try:
                if float(match.group(1)) > 0:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def _prompt_sample_reason(prompt_type: str, user_prompt: str, output: str) -> str:
    if _LOGGED_PROMPT_SAMPLE_COUNTS.get(prompt_type, 0) == 0:
        return "first_sample"

    combined = f"{user_prompt}\n{output}"
    ped_patterns = [
        r"\bped_queue\s*=\s*([0-9]+(?:\.[0-9]+)?)",
        r"\bped_max_wait\s*=\s*([0-9]+(?:\.[0-9]+)?)",
        r"\bped_approach\s*=\s*([0-9]+(?:\.[0-9]+)?)",
    ]
    wait_patterns = [
        r"\bmax_wait\s*=\s*([0-9]+(?:\.[0-9]+)?)",
        r"max vehicle wait time\s*:\s*([0-9]+(?:\.[0-9]+)?)",
        r"\bover_limit\s*=\s*([0-9]+(?:\.[0-9]+)?)",
        r"vehicles waiting beyond [0-9]+s\)\s*:?\s*([0-9]+(?:\.[0-9]+)?)",
    ]
    queue_patterns = [
        r"\bqueue\s*=\s*([0-9]+(?:\.[0-9]+)?)",
        r"\bherald_pred\s*=\s*([0-9]+(?:\.[0-9]+)?)",
        r"Current total queue \(waiting vehicles\)\s*:\s*([0-9]+(?:\.[0-9]+)?)",
        r'"predicted_queue"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
    ]

    if prompt_type == "controller" and _has_positive(ped_patterns, combined):
        return "pedestrian_pressure"
    if _has_positive(wait_patterns, combined):
        return "vehicle_wait_pressure"
    if _has_positive(queue_patterns, combined):
        return "vehicle_queue_pressure"
    return ""


def _maybe_log_prompt_sample(system_prompt: str, user_prompt: str, output: str) -> None:
    prompt_type = _prompt_type(system_prompt)
    reason = _prompt_sample_reason(prompt_type, user_prompt, output)
    if not reason:
        return

    key = (prompt_type, reason)
    if key in _LOGGED_PROMPT_SAMPLE_KEYS:
        return
    if _LOGGED_PROMPT_SAMPLE_COUNTS.get(prompt_type, 0) >= _prompt_sample_limit():
        return

    record = {
        "timestamp": datetime.now().isoformat(),
        "prompt_type": prompt_type,
        "sample_reason": reason,
        "sample_index_for_prompt_type": _LOGGED_PROMPT_SAMPLE_COUNTS.get(prompt_type, 0) + 1,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "output": output,
    }
    path = _prompt_sample_path()
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    _LOGGED_PROMPT_SAMPLE_KEYS.add(key)
    _LOGGED_PROMPT_SAMPLE_COUNTS[prompt_type] = (
        _LOGGED_PROMPT_SAMPLE_COUNTS.get(prompt_type, 0) + 1
    )


def init_llm(model_path: str, max_model_len: int = 5120,
             temperature: float = 0.1, top_p: float = 0.9,
             max_tokens: int = 512,
             tensor_parallel_size: int = 2,
             gpu_memory_utilization: float = 0.85,
             dtype: str = "bfloat16") -> None:
    """Load the vLLM engine once. Safe to call multiple times."""
    global _LLM, _TOKENIZER, _SAMPLING_PARAMS
    if _LLM is not None:
        return

    import os
    from vllm import LLM, SamplingParams

    # Allow env-var overrides so the slurm script can tune without code changes
    tensor_parallel_size = int(
        os.environ.get("LLM_TENSOR_PARALLEL_SIZE", tensor_parallel_size))
    gpu_memory_utilization = float(
        os.environ.get("LLM_GPU_MEMORY_UTILIZATION", gpu_memory_utilization))
    max_model_len = int(
        os.environ.get("LLM_MAX_MODEL_LEN", max_model_len))
    dtype = os.environ.get("LLM_DTYPE", dtype)
    enforce_eager = bool(int(os.environ.get("LLM_ENFORCE_EAGER", 0)))

    llm = LLM(
        model_path,
        max_model_len=max_model_len,
        trust_remote_code=True,
        enforce_eager=enforce_eager,
        dtype=dtype,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    tokenizer = _resolve_tokenizer(llm)
    stop_ids = _stop_token_ids(tokenizer)

    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        stop_token_ids=stop_ids or None,
    )

    _LLM = llm
    _TOKENIZER = tokenizer
    _SAMPLING_PARAMS = sampling_params


def batch_generate(user_prompts: list[str], system_prompts: list[str]) -> list[str]:
    """
    Run a single vLLM batch.
    len(user_prompts) == len(system_prompts); one system prompt per item.
    Returns list of generated strings (same length).
    """
    if _LLM is None:
        raise RuntimeError("Call init_llm() before batch_generate()")

    formatted = []
    for sys_p, usr_p in zip(system_prompts, user_prompts):
        messages = [
            {"role": "system", "content": sys_p},
            {"role": "user",   "content": usr_p},
        ]
        text = _TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        formatted.append(text)

    try:
        outputs = _LLM.generate(formatted, _SAMPLING_PARAMS, use_tqdm=False)
    except TypeError:
        outputs = _LLM.generate(formatted, _SAMPLING_PARAMS)
    texts = [o.outputs[0].text for o in outputs]
    for sys_p, usr_p, text in zip(system_prompts, user_prompts, texts):
        _maybe_log_prompt_sample(sys_p, usr_p, text)
    return texts
