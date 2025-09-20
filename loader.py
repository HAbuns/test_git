import torch
import platform
import psutil
import logging
from transformers import AutoModel, AutoTokenizer
from pathlib import Path
import os

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

MODEL_NAME = "5CD-AI/Vintern-1B-v3_5"

def get_device_info(device=None, memory_info=None):
    """Get system + optional device info"""
    info = {
        "system": platform.system(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "mps_available": torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False,
        "cpu_count": psutil.cpu_count(),
        "memory_total": f"{psutil.virtual_memory().total / (1024**3):.1f} GB",
        "memory_available": f"{psutil.virtual_memory().available / (1024**3):.1f} GB",
    }

    if device:
        info["device"] = str(device)
    if memory_info:
        info["memory_info"] = memory_info
    return info

def select_optimal_device():
    """Select and log the best device"""
    device = None
    memory_info = None

    if torch.cuda.is_available():
        device = torch.device("cuda")
        memory_info = f"{torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB"
        logger.info(f"✅ Using CUDA GPU: {torch.cuda.get_device_name(0)} ({memory_info})")

    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
        memory_info = "Apple MPS Unified Memory"
        logger.info(f"✅ Using Apple MPS: {memory_info}")

    else:
        device = torch.device("cpu")
        memory_info = f"{psutil.virtual_memory().total / (1024**3):.1f} GB"
        logger.info(f"✅ Using CPU: {platform.processor()} ({memory_info})")

    device_info = get_device_info(device, memory_info)
    return device, device_info

def get_model_dtype(device):
    return torch.float16 if device.type == "cuda" else torch.float32

def configure_torch_settings(device):
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    elif device.type == "mps":
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    else:
        torch.set_num_threads(min(4, psutil.cpu_count()))
        torch.set_num_interop_threads(1)
    torch.jit.set_fusion_strategy([("STATIC", 2), ("DYNAMIC", 2)])

def load_model():
    try:
        device, device_info = select_optimal_device()
        configure_torch_settings(device)
        dtype = get_model_dtype(device)

        logger.info(f"📥 Loading model: {MODEL_NAME}")
        logger.info(f"📦 Torch dtype: {dtype}")
        logger.info(f"📱 Device: {device_info['device']}")

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            use_fast=False,
            cache_dir=Path.home() / ".cache" / "huggingface"
        )

        model_kwargs = {
            "torch_dtype": dtype,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
            "cache_dir": Path.home() / ".cache" / "huggingface"
        }

        if device.type == "cuda":
            model_kwargs["device_map"] = "auto"
            model_kwargs["use_flash_attn"] = False
        else:
            model_kwargs["use_flash_attn"] = False

        model = AutoModel.from_pretrained(MODEL_NAME, **model_kwargs)

        if device.type != "cuda":
            model = model.to(device)

        model.eval()

        if device.type == "cuda":
            torch.cuda.empty_cache()

        try:
            if hasattr(torch, 'compile') and device.type in ['cuda', 'cpu']:
                logger.info("🔧 Compiling model...")
                model = torch.compile(model, mode='reduce-overhead')
        except Exception as e:
            logger.warning(f"⚠️ Model compile failed: {e}")

        logger.info("✅ Model loaded successfully!")
        return tokenizer, model, device

    except Exception as e:
        logger.error(f"🔥 Failed to load model: {str(e)}")
        raise

def get_memory_usage(device):
    if device.type == "cuda":
        return {
            "allocated": f"{torch.cuda.memory_allocated() / (1024**3):.2f} GB",
            "cached": f"{torch.cuda.memory_reserved() / (1024**3):.2f} GB"
        }
    elif device.type == "mps":
        return {
            "allocated": f"{torch.mps.current_allocated_memory() / (1024**3):.2f} GB" if hasattr(torch.mps, 'current_allocated_memory') else "N/A",
            "driver_allocated": f"{torch.mps.driver_allocated_memory() / (1024**3):.2f} GB" if hasattr(torch.mps, 'driver_allocated_memory') else "N/A"
        }
    else:
        mem = psutil.virtual_memory()
        return {
            "system_used": f"{(mem.total - mem.available) / (1024**3):.2f} GB",
            "system_percent": f"{mem.percent}%",
        }

def print_device_summary(device_info):
    print("\n🔍 DEVICE SUMMARY:")
    for k, v in device_info.items():
        print(f" - {k}: {v}")
