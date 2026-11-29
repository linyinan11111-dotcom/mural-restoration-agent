# -*- coding: utf-8 -*-
from .base import InpaintUnsupported, Provider, ProviderError, VisionResult
from .deepseek import DeepSeekProvider


PROVIDERS = {
    "deepseek": DeepSeekProvider,
}


def create_provider(settings) -> Provider | None:
    kind = (settings.provider or "deepseek").lower()
    cls = PROVIDERS.get(kind)
    if cls is None:
        return None
    if kind == "deepseek" and not settings.deepseek_ready:
        return None
    return cls(settings)


def list_providers(settings) -> list[dict]:
    return [
        {
            "id": "deepseek",
            "name": "DeepSeek",
            "ready": settings.deepseek_ready,
            "supports_vision": True,
            "supports_inpaint": False,
            "supports_text": True,
            "note": "deepseek-flash 可看图并返回文本（缺损框、建议、流程）。不能生成修补像素，API 修补会回退到本地模型。",
            "default": True,
        },
        {
            "id": "openai",
            "name": "OpenAI 兼容接口",
            "ready": bool(settings.openai_api_key and settings.openai_model),
            "supports_vision": True,
            "supports_inpaint": False,
            "supports_text": True,
            "note": "预留的其他 API 接口，当前默认不启用。",
            "default": False,
        },
        {
            "id": "local",
            "name": "仅本地",
            "ready": True,
            "supports_vision": False,
            "supports_inpaint": True,
            "supports_text": True,
            "note": "本地残差检测 + 分类修复 + Lab 色彩增强，无需 API key。",
            "default": False,
        },
    ]
