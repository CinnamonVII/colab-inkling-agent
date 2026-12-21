"""GPU tier detection and model/sampling configuration."""

from __future__ import annotations

# Unsloth dynamic v3.1 GGUFs are the best-measured Qwen4 builds: built-in MTP draft
# head, swappable engram (PLE) table, mmproj for vision, and the lowest KLD at a
# given size. Sizes below are GPU-resident weights with the engram kept on CPU.
QWEN4_GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
L4_GGUF_REPO = "nokeepai/Qwen4-35B-A3B-Unbound-GGUF"
DEFAULT_L4_24_MODEL = f"{L4_GGUF_REPO}:IQ4_XS"  # ~20.5 GB on GPU
DEFAULT_A100_40_MODEL = f"{QWEN4_GGUF_REPO}:UD-Q5_K_M"  # ~27.0 GB on GPU
DEFAULT_A100_80_MODEL = f"{QWEN4_GGUF_REPO}:UD-Q8_K_XL"  # ~40.5 GB on GPU
DEFAULT_A100_80_VLLM_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_A100_80_OLLAMA_MODEL = "qwen4"


def _is_qwen4_model(model_ref: str) -> bool:
    """Whether the selected GGUF is a Qwen4 build (MTP draft head + engram table).

    Every Qwen4 repo used by the launcher has "Qwen4" in its ref. Alternative
    models (e.g. Qwen3.5-based GGUFs) do not, and must not receive Qwen4-only
    llama.cpp flags or the server will fail to start.
    """
    return "qwen4" in model_ref.lower()


# Official Qwen4 thinking-mode sampling settings.
_QWEN4_SAMPLING = {
    "default_temp": 1.0,
    "default_top_p": 0.95,
    "default_top_k": 20,
    "default_min_p": 0.0,
    "default_presence_penalty": 0.0,
}


def resolve_tier_config(
    vram_gb: float,
    gpu_name: str = "Unknown GPU",
    tier_override: str = "auto",
    a100_40_model: str = DEFAULT_A100_40_MODEL,
    a100_80_backend: str = "llama",
    context_len_override: int = 0,
    l4_24_model: str = DEFAULT_L4_24_MODEL,
    a100_80_model: str = DEFAULT_A100_80_MODEL,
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
            "model_ref": l4_24_model,
            "context_len": int(context_len_override) or 32768,
            "port": 8000,
            "mtp_draft": 2,
            "offload_engram": True,
            # Smaller quants loop occasionally; min_p/presence guard that case.
            "default_min_p": 0.01 if "IQ1" in l4_24_model or "IQ2_XXS" in l4_24_model else 0.0,
            "default_presence_penalty": 1.5 if "IQ1" in l4_24_model or "IQ2_XXS" in l4_24_model else 0.0,
        }
    elif tier == "A100_40GB":
        cfg = {
            "tier": tier,
            "backend": "llama",
            "model_ref": a100_40_model,
            "context_len": int(context_len_override) or 65536,
            "port": 8000,
            "mtp_draft": 2,
            "offload_engram": True,
        }
    elif tier == "A100_80GB":
        if a100_80_backend == "ollama":
            cfg = {
                "tier": tier,
                "backend": "ollama",
                "model_ref": DEFAULT_A100_80_OLLAMA_MODEL,
                "context_len": int(context_len_override) or 131072,
                "port": 11434,
            }
        elif a100_80_backend == "vllm":
            cfg = {
                "tier": tier,
                "backend": "vllm",
                "model_ref": DEFAULT_A100_80_VLLM_MODEL,
                "fallback_model_ref": "Qwen/Qwen4-35B-A3B",
                "context_len": int(context_len_override) or 131072,
                "port": 8000,
                "mtp_draft": 3,
            }
        elif a100_80_backend == "llama":
            cfg = {
                "tier": tier,
                "backend": "llama",
                "model_ref": a100_80_model,
                "context_len": int(context_len_override) or 131072,
                "port": 8000,
                "mtp_draft": 2,
                "offload_engram": True,
            }
        else:
            raise ValueError(f"Unsupported A100_80 backend: {a100_80_backend}")
    else:
        raise ValueError(f"Unsupported tier: {tier}")

    # MTP speculative decoding and the per-layer token embedding (engram)
    # offload are Qwen4-only. Drop them for any alternative model so the
    # dropdown options (e.g. Qwen3.5-based humanizer) start cleanly.
    cfg["is_qwen4"] = _is_qwen4_model(str(cfg["model_ref"]))
    if not cfg["is_qwen4"]:
        cfg["mtp_draft"] = 0
        cfg["offload_engram"] = False

    for key, value in _QWEN4_SAMPLING.items():
        cfg.setdefault(key, value)
    cfg["gpu_name"] = gpu_name
    cfg["vram_gb"] = round(float(vram_gb), 2)
    cfg["api_base_url"] = f"http://127.0.0.1:{cfg['port']}/v1"
    return cfg


def detect_gpu_and_tier(
    tier_override: str = "auto",
    a100_40_model: str = DEFAULT_A100_40_MODEL,
    a100_80_backend: str = "llama",
    context_len_override: int = 0,
    l4_24_model: str = DEFAULT_L4_24_MODEL,
    a100_80_model: str = DEFAULT_A100_80_MODEL,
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
        l4_24_model=l4_24_model,
        a100_80_model=a100_80_model,
    )
