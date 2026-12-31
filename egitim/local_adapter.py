"""Qwen temel modelini ve aynı modelin PEFT adaptörünü bir GPU'da çalıştırır."""

from __future__ import annotations

import gc
import json
import os
import threading
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
_LOCK = threading.RLock()
_CACHE = None


def adapter_dir():
    if os.environ.get("DENEY_ADAPTOR"):
        return Path(os.environ["DENEY_ADAPTOR"]).expanduser()
    base = ROOT / "ciktilar"
    path = base / "ek_egitim.json"
    chosen = json.loads(path.read_text(encoding="utf-8-sig"))["secilen"] if path.exists() else "adaptor"
    if chosen not in ("adaptor", "tekrar_adaptoru"):
        raise ValueError("Geçersiz adaptör seçimi.")
    return base / chosen


def adapter_available():
    path = adapter_dir()
    return all((path / name).is_file() for name in ("adapter_config.json", "adapter_model.safetensors"))


def identity():
    """Karşılaştırmada iki kullanım da adaptörün eğitildiği temel sürümü seçer."""
    if adapter_available():
        cfg = json.loads((adapter_dir() / "adapter_config.json").read_text(encoding="utf-8"))
        model_id, revision = cfg["base_model_name_or_path"], cfg["revision"]
    else:
        model_id = os.environ.get("DENEY_HF_MODEL", DEFAULT_MODEL)
        revision = None
    if model_id != DEFAULT_MODEL or not isinstance(revision, str) or len(revision) != 40:
        raise ValueError("Desteklenen Qwen kod modeli ve 40 haneli model sürümü gerekli.")
    if any(ch not in "0123456789abcdef" for ch in revision):
        raise ValueError("Adaptördeki model sürümü geçersiz.")
    return model_id, revision


def load_base(model_id, revision):
    """Eğitim ve çıkarım aynı sabit HF sürümünü aynı NF4 ayarlarıyla yükler."""
    import torch
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("Yerel NF4 modeli için CUDA destekli PyTorch ve bir NVIDIA GPU gerekli.")
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability(0) < (6, 0):
        raise RuntimeError("GPU'nun NF4 işlem desteği yetersiz.")
    compute = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported() else torch.float16
    kwargs = dict(revision=revision, token=False, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, **kwargs, use_safetensors=True, dtype=compute,
        quantization_config=quant, device_map={"": 0},
    )
    if not getattr(model, "is_loaded_in_4bit", False) or not any(
        isinstance(m, bnb.nn.Linear4bit) for m in model.modules()
    ):
        raise RuntimeError("Modelin NF4 olarak yüklendiği doğrulanamadı.")
    return model, tokenizer, compute


def _session(want_adapter):
    global _CACHE
    model_id, revision = identity()
    path = adapter_dir()
    present = adapter_available()
    if want_adapter and not present:
        raise RuntimeError("Eğitilmiş adaptör bulunamadı. Proje kökünde python -m egitim.training çalıştır.")
    weight = path / "adapter_model.safetensors"
    stamp = (str(path.resolve()), weight.stat().st_mtime_ns, weight.stat().st_size) if present else None
    key = (model_id, revision, stamp)
    if _CACHE is None or _CACHE[0] != key:
        import torch
        _CACHE = None
        gc.collect()
        torch.cuda.empty_cache()
        model, tokenizer, compute = load_base(model_id, revision)
        if present:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(path), is_trainable=False)
        model.eval()
        _CACHE = (key, model, tokenizer, compute, present)
    return _CACHE[1:]
