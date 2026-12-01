"""GPU tier detection and model/sampling configuration."""

from __future__ import annotations

DEFAULT_A100_40_MODEL = "orcarouter/Qwen3.8-27B-Uncensored-GGUF:Q8_0"


def resolve_tier_config(
    vram_gb: float,
    gpu_name: str = "Unknown GPU",
    tier_override: str = "auto",
    a100_40_model: str = DEFAULT_A100_40_MODEL,
    a100_80_backend: str = "vllm",
    context_len_override: int = 0,
) -> dict:
    """Resolve model, backend, context length, and sampling defaults from VRAM or explicit override."""
    if tier_override != "auto":
        tier = tier_override
    elif vram_gb >= 70:
        tier = "A100_80GB"
    elif vram_gb >= 35:
        tier = "A100_40GB"
    elif vram_gb >= 18:
        tier = "L4_24GB"
    else:
        raise RuntimeError(
            f"Detected {gpu_name} ({vram_gb:.1f} GB VRAM). "
            "At least a 24 GB NVIDIA L4 GPU is required."
        )

    if tier == "L4_24GB":
        cfg = {
            "tier": tier,
            "backend": "llama",
            "model_ref": "nokeepai/Inkling-2-Mini-Unbound-GGUF:Q4_K_M",
            "context_len": int(context_len_override) or 32768,
            "port": 8000,
            # Inkling 2 Mini agentic/tool sampling defaults (avoid top_p=0.95 truncation)
            "default_temp": 0.6,
            "default_top_p": 1.0,
        }
    elif tier == "A100_40GB":
        cfg = {
            "tier": tier,
            "backend": "llama",
            "model_ref": a100_40_model,
            "context_len": int(context_len_override) or 32768,
            "port": 8000,
            "default_temp": 0.2,
            "default_top_p": 0.95,
        }
    elif tier == "A100_80GB":
        if a100_80_backend == "ollama":
            cfg = {
                "tier": tier,
                "backend": "ollama",
                "model_ref": "brianmatzelle/gpt-oss-heretic:120b",
                "context_len": int(context_len_override) or 131072,
                "port": 11434,
                "default_temp": 0.6,
                "default_top_p": 1.0,
            }
        elif a100_80_backend == "vllm":
            cfg = {
                "tier": tier,
                "backend": "vllm",
                "model_ref": "huihui-ai/Huihui-gpt-oss-120b-mxfp4-abliterated",
                "fallback_model_ref": "batsclamp/Huihui-gpt-oss-120b-mxfp4-abliterated",
                "context_len": int(context_len_override) or 131072,
                "port": 8000,
                "default_temp": 0.6,
                "default_top_p": 1.0,
            }
        else:
            raise ValueError(f"Unsupported A100_80 backend: {a100_80_backend}")
    else:
        raise ValueError(f"Unsupported tier: {tier}")

    cfg["gpu_name"] = gpu_name
    cfg["vram_gb"] = round(float(vram_gb), 2)
    cfg["api_base_url"] = f"http://127.0.0.1:{cfg['port']}/v1"
    return cfg


def detect_gpu_and_tier(
    tier_override: str = "auto",
    a100_40_model: str = DEFAULT_A100_40_MODEL,
    a100_80_backend: str = "vllm",
    context_len_override: int = 0,
) -> dict:
    """Inspect attached CUDA GPU via PyTorch and return the active tier configuration."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected! In Colab go to Runtime -> Change runtime type and select L4 or A100."
        )

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    return resolve_tier_config(
        vram_gb=vram_gb,
        gpu_name=gpu_name,
        tier_override=tier_override,
        a100_40_model=a100_40_model,
        a100_80_backend=a100_80_backend,
        context_len_override=context_len_override,
    )
