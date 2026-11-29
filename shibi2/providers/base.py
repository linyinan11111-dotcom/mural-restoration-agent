# -*- coding: utf-8 -*-
"""Pluggable model-provider interface.

Providers may implement vision analysis, textual planning, colour advice, and
(optionally) pixel inpainting. DeepSeek currently supports the first three
only; inpaint() is reserved so another image-generating provider can be
plugged in later without changing the rest of the app.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ProviderError(RuntimeError):
    pass


class InpaintUnsupported(ProviderError):
    """Raised when a provider cannot generate repair pixels."""


@dataclass
class VisionResult:
    items: list[dict] = field(default_factory=list)
    color_advice: dict = field(default_factory=dict)
    summary: str = ""
    raw_text: str = ""
    model: str = ""
    provider: str = ""

    def to_dict(self) -> dict:
        return {
            "items": self.items,
            "color_advice": self.color_advice,
            "summary": self.summary,
            "model": self.model,
            "provider": self.provider,
        }


class Provider:
    name = "base"
    supports_vision = False
    supports_inpaint = False
    supports_text = False

    def analyze_damage(self, image, preview=None, scale: float = 1.0) -> VisionResult:
        raise ProviderError(f"{self.name} 不支持图像识别。")

    def plan_repair(self, image, labels, local_plan: list[dict], color_advice: dict) -> dict:
        raise ProviderError(f"{self.name} 不支持修复规划。")

    def inpaint(self, image, labels, color_map=None) -> tuple[Any, dict]:
        raise InpaintUnsupported(
            f"{self.name} 不能生成修补像素。接口已保留，当前请使用本地模型。"
        )

    def suggest_color(self, image, local_advice: dict) -> dict:
        return local_advice
