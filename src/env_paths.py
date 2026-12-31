import os
from pathlib import Path

EXP_ROOT = Path(os.environ.get("EXP_ROOT", Path(__file__).resolve().parent.parent))
DATA_DIR = EXP_ROOT / "data"
CACHE_DIR = EXP_ROOT / ".cache"
FEATURE_CACHE_DIR = EXP_ROOT / "feature_cache"
RUNS_DIR = EXP_ROOT / "runs"
ARCHIVES_DIR = EXP_ROOT / "archives"


def configure_local_caches() -> dict[str, str]:
    env_map = {
        "TORCH_HOME": str(CACHE_DIR / "torch"),
        "HF_HOME": str(CACHE_DIR / "huggingface"),
        "HF_HUB_CACHE": str(CACHE_DIR / "huggingface" / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(CACHE_DIR / "huggingface" / "hub"),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "TIMM_CACHE_DIR": str(CACHE_DIR / "timm"),
        "PIP_CACHE_DIR": str(CACHE_DIR / "pip"),
    }
    for k, v in env_map.items():
        if k != "HF_HUB_DISABLE_SYMLINKS_WARNING":
            Path(v).mkdir(parents=True, exist_ok=True)
        os.environ[k] = v
    return env_map
