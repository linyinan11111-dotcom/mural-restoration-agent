# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import os
import sys

ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent.parent
)
VENDOR = ROOT / "_vendor"
if VENDOR.is_dir() and str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))


def load_env(path: Path | None = None) -> None:
    path = path or (ROOT / ".env")
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _official_default() -> Path:
    env = os.environ.get("SHIBI_OFFICIAL_ROOT")
    if env:
        return Path(env)
    candidates = [
        Path(r"D:\lyn\壁画修复agent"),
        ROOT.parent / "壁画修复agent",
        ROOT.parent / "mural-restoration-agent",
        ROOT.parent / "shibi-1.0",
        ROOT / "official",
    ]
    for candidate in candidates:
        if (candidate / "mural_agent").is_dir() or (candidate / "models" / "big-lama.pt").is_file():
            return candidate
    return Path(r"D:\lyn\壁画修复agent")


@dataclass
class Settings:
    official_root: Path
    data_dir: Path
    device: str = "auto"
    lama_max_side: int = 1024
    provider: str = "deepseek"
    deepseek_api_key: str = ""
    deepseek_api_base: str = "https://api.deepseek.com"
    deepseek_vision_model: str = "deepseek-flash"
    deepseek_text_model: str = "deepseek-flash"
    openai_api_key: str = ""
    openai_api_base: str = "https://api.openai.com/v1"
    openai_model: str = ""
    api_timeout: float = 90.0

    @property
    def models_dir(self) -> Path:
        return ROOT / "models"

    @property
    def mural_inpaint_weight(self) -> Path:
        return self.models_dir / "mural_inpaint.pt"

    @property
    def damage_refine_weight(self) -> Path:
        return self.models_dir / "damage_refine.pt"

    @property
    def lama_model(self) -> Path:
        official = self.official_root / "models" / "big-lama.pt"
        local = self.models_dir / "big-lama.pt"
        return official if official.is_file() else local

    @property
    def sam_model(self) -> Path:
        return self.official_root / "models" / "sam2"

    @property
    def vision_model(self) -> Path:
        return self.official_root / "models" / "qwen-vl"

    @property
    def diffusion_model(self) -> Path:
        return self.official_root / "models" / "sd-inpainting"

    @property
    def deepseek_ready(self) -> bool:
        return bool(self.deepseek_api_key.strip())

    @property
    def api_ready(self) -> bool:
        if self.provider == "deepseek":
            return self.deepseek_ready
        if self.provider == "openai":
            return bool(self.openai_api_key.strip() and self.openai_model.strip())
        return False

    def to_public_dict(self) -> dict:
        """Status for the UI. Never includes secret values."""
        return {
            "official_root": str(self.official_root),
            "data_dir": str(self.data_dir),
            "device": self.device,
            "provider": self.provider,
            "deepseek_ready": self.deepseek_ready,
            "api_ready": self.api_ready,
            "deepseek_api_base": self.deepseek_api_base,
            "deepseek_vision_model": self.deepseek_vision_model,
            "deepseek_text_model": self.deepseek_text_model,
            "lama_available": self.lama_model.is_file(),
            "sam_available": (self.sam_model / "model.safetensors").is_file(),
            "qwen_available": (self.vision_model / "model.safetensors").is_file(),
            "diffusion_available": (self.diffusion_model / "model_index.json").is_file(),
            "mural_inpaint_available": self.mural_inpaint_weight.is_file(),
            "damage_refine_available": self.damage_refine_weight.is_file(),
            "key_present": self.deepseek_ready,
        }

    @classmethod
    def from_env(cls) -> "Settings":
        load_env()
        official = Path(os.getenv("SHIBI_OFFICIAL_ROOT", str(_official_default())))
        data = Path(os.getenv("SHIBI_DATA_DIR", str(ROOT / "data")))
        if not data.is_absolute():
            data = (ROOT / data).resolve()
        return cls(
            official_root=official,
            data_dir=data,
            device=os.getenv("SHIBI_DEVICE", "auto"),
            lama_max_side=int(os.getenv("SHIBI_LAMA_MAX_SIDE", "1024")),
            provider=os.getenv("SHIBI_PROVIDER", "deepseek"),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
            deepseek_api_base=os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com").rstrip("/"),
            deepseek_vision_model=os.getenv("DEEPSEEK_VISION_MODEL", "deepseek-flash"),
            deepseek_text_model=os.getenv("DEEPSEEK_TEXT_MODEL", "deepseek-flash"),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_api_base=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1").rstrip("/"),
            openai_model=os.getenv("OPENAI_MODEL", ""),
            api_timeout=float(os.getenv("SHIBI_API_TIMEOUT", "90")),
        )

    def save_key(self, provider: str, api_key: str, base_url: str = "", model: str = "") -> None:
        """Write key to the local untracked .env. Never logs the value."""
        provider = (provider or "deepseek").strip().lower()
        api_key = (api_key or "").strip()
        env_path = ROOT / ".env"
        existing = {}
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8-sig").splitlines():
                if line.strip() and not line.strip().startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    existing[k.strip()] = v.strip()
        if provider == "deepseek":
            existing["DEEPSEEK_API_KEY"] = api_key
            if base_url:
                existing["DEEPSEEK_API_BASE"] = base_url.rstrip("/")
            if model:
                existing["DEEPSEEK_VISION_MODEL"] = model
                existing["DEEPSEEK_TEXT_MODEL"] = model
            existing["SHIBI_PROVIDER"] = "deepseek"
            self.deepseek_api_key = api_key
            self.provider = "deepseek"
            if base_url:
                self.deepseek_api_base = base_url.rstrip("/")
            if model:
                self.deepseek_vision_model = model
                self.deepseek_text_model = model
        elif provider == "local":
            existing["SHIBI_PROVIDER"] = "local"
            self.provider = "local"
        elif provider == "openai":
            existing["OPENAI_API_KEY"] = api_key
            if base_url:
                existing["OPENAI_API_BASE"] = base_url.rstrip("/")
            if model:
                existing["OPENAI_MODEL"] = model
            existing["SHIBI_PROVIDER"] = "openai"
            self.openai_api_key = api_key
            self.provider = "openai"
            if base_url:
                self.openai_api_base = base_url.rstrip("/")
            if model:
                self.openai_model = model
        existing.setdefault("SHIBI_OFFICIAL_ROOT", str(self.official_root))
        lines = [f"{k}={v}" for k, v in existing.items()]
        env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.environ.update(existing)
