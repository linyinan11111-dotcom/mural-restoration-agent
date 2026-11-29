# -*- coding: utf-8 -*-
"""DeepSeek API provider.

Official docs (2026): deepseek-flash accepts image+text and returns text only.
deepseek-v4-pro is text-only. Neither model generates images, so inpaint()
raises InpaintUnsupported and the pipeline falls back to local models.
"""
from __future__ import annotations

from io import BytesIO
import base64
import json
import re

from PIL import Image
import numpy as np

from .base import InpaintUnsupported, Provider, ProviderError, VisionResult

DAMAGE_TYPES = ["crack", "paint_loss", "plaster_loss", "flaking", "stain", "dense_pits", "other"]

ANALYZE_PROMPT = """你是壁画照片数字修补的辅助分析员，不是文物定稿权威。
请观察这张壁画照片，找出可见的缺损，并给出色彩增强建议。
缺损类型只能用：crack（裂缝）、paint_loss（颜料缺失）、plaster_loss（地仗缺失）、flaking（起甲）、stain（污渍）、dense_pits（密集小坑）、other。
特别注意：光背、墙面、肉色上密布的小坑和斑点很容易被漏掉，若存在请用 dense_pits 报告，可用一个或多个框覆盖密集区域，不必给每个坑单独一框。
不要把正常勾线、纹饰边缘、照片颗粒当成缺损。不确定就不要报。
bbox 使用当前这张图的像素坐标 [x0,y0,x1,y1]，原点在左上角。
只返回一个 JSON 对象，不要 Markdown，不要解释：
{
  "items":[{"type":"dense_pits","bbox":[0,0,10,10],"size":"small|medium|large","confidence":0.0,"evidence":""}],
  "summary":"一句话概述",
  "color_advice":{"strength":0.35,"note":"建议用 Lab vibrance 的理由，strength 为 0 到 0.7"}
}
"""

PLAN_PROMPT = """你是壁画照片数字修补的规划助手。下面是本地检测与建议的修复流程。
请在不改动“像素由本地模型修补”这一前提的情况下，用中文给出：
1) 对流程是否合理的简短评价（可以建议调整顺序或某一类改用 ns/telea/lama/color）；
2) 逐步修改流程（编号列表）；
3) 色彩增强是否建议执行及建议强度。
强调：结果只是对照片的数字修补/增强，不是历史原貌或文物定稿。
不要发明本机没有的模型。不要建议默认使用高强度扩散重绘五官。
只返回 JSON：{"evaluation":"...","steps":[{"title":"...","detail":"..."}],"color":{"apply":true,"strength":0.35,"note":"..."},"warnings":["..."]}
"""


def _encode_jpeg(image: np.ndarray, max_side: int = 1024, quality: int = 88) -> str:
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8))
    w, h = pil.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1:
        pil = pil.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=quality, subsampling=0)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_json(text: str) -> dict:
    if not text:
        raise ProviderError("DeepSeek 返回为空。")
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S)
    candidates = [text]
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        candidates.append(match.group(0))
    # Common repairs: trailing commas, smart quotes.
    repaired = text.replace("“", "\"").replace("”", "\"").replace("‘", "'").replace("’", "'")
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    candidates.append(repaired)
    if match:
        chunk = re.sub(r",\s*([}\]])", r"\1", match.group(0))
        candidates.append(chunk)
    last = None
    for cand in candidates:
        try:
            data = json.loads(cand)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError as exc:
            last = exc
    raise ProviderError(f"DeepSeek 返回无法解析为 JSON（{type(last).__name__ if last else 'error'}）。")


def _normalize_items(data: dict, width: int, height: int) -> list[dict]:
    items = []
    for raw in data.get("items") or []:
        typ = str(raw.get("type") or "other")
        if typ not in DAMAGE_TYPES:
            typ = "other"
        bbox = raw.get("bbox") or raw.get("box") or []
        if len(bbox) != 4:
            continue
        try:
            x0, y0, x1, y1 = [int(float(v)) for v in bbox]
        except (TypeError, ValueError):
            continue
        x0, x1 = sorted((max(0, x0), min(width, x1)))
        y0, y1 = sorted((max(0, y0), min(height, y1)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        conf = raw.get("confidence", 0.5)
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = 0.5
        items.append({
            "type": typ,
            "bbox": [x0, y0, x1, y1],
            "size": raw.get("size") or "uncertain",
            "confidence": max(0.0, min(1.0, conf)),
            "evidence": str(raw.get("evidence") or "")[:300],
        })
    return items[:40]



def _ssl_verify():
    """Prefer the Windows certificate store when a local proxy/AV inspects TLS.

    Official Python wheels talk to OpenSSL, which may reject a corporate or
    antivirus intercept root that Windows itself already trusts.  The optional
    ``truststore`` package (vendored under _vendor/) uses the system store.
    """
    try:
        import ssl
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        return True


class DeepSeekProvider(Provider):
    name = "deepseek"
    supports_vision = True
    supports_inpaint = False
    supports_text = True

    def __init__(self, settings):
        self.settings = settings

    def _client(self):
        try:
            import httpx
        except ImportError as exc:
            raise ProviderError("缺少 httpx，无法调用 DeepSeek。") from exc
        if not self.settings.deepseek_api_key:
            raise ProviderError("未配置 DeepSeek API key。可在设置中填写，或在项目 .env 里写入 DEEPSEEK_API_KEY。")
        return httpx.Client(
            base_url=self.settings.deepseek_api_base,
            headers={"Authorization": f"Bearer {self.settings.deepseek_api_key}"},
            timeout=self.settings.api_timeout,
            verify=_ssl_verify(),
        )

    def _chat(self, messages, model: str, json_mode: bool = True) -> str:
        payload = {"model": model, "messages": messages}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            with self._client() as client:
                response = client.post("/chat/completions", json=payload)
                if response.status_code >= 400:
                    raise ProviderError(f"DeepSeek HTTP {response.status_code}：调用失败。")
                data = response.json()
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"DeepSeek 请求失败：{type(exc).__name__}") from exc
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("DeepSeek 响应格式异常。") from exc

    def analyze_damage(self, image, preview=None, scale: float = 1.0) -> VisionResult:
        frame = preview if preview is not None else image
        h, w = frame.shape[:2]
        b64 = _encode_jpeg(frame)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ANALYZE_PROMPT + f"\n当前图像尺寸：{w}x{h}。"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ]
        text = self._chat(messages, self.settings.deepseek_vision_model)
        try:
            data = _parse_json(text)
        except ProviderError:
            retry = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "上一次输出不是合法 JSON。请只重新输出一个完整 JSON 对象，不要 Markdown，不要解释。"},
            ]
            text = self._chat(retry, self.settings.deepseek_vision_model)
            data = _parse_json(text)
        items = _normalize_items(data, w, h)
        advice = data.get("color_advice") or {}
        try:
            strength = float(advice.get("strength", 0.35))
        except (TypeError, ValueError):
            strength = 0.35
        color_advice = {
            "strength": max(0.0, min(0.7, strength)),
            "note": str(advice.get("note") or ""),
        }
        return VisionResult(
            items=items,
            color_advice=color_advice,
            summary=str(data.get("summary") or ""),
            raw_text=text,
            model=self.settings.deepseek_vision_model,
            provider=self.name,
        )

    def plan_repair(self, image, labels, local_plan: list[dict], color_advice: dict) -> dict:
        from shibi2.legend import KEY_TO_ID
        payload = {
            "local_plan": local_plan,
            "color_advice": color_advice,
            "stats": {k: int((labels == i).sum()) for k, i in KEY_TO_ID.items() if i and (labels == i).any()},
        }
        content = [
            {"type": "text", "text": PLAN_PROMPT + "\n本地规划如下：\n" + json.dumps(payload, ensure_ascii=False)},
        ]
        if image is not None:
            content.append({
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + _encode_jpeg(image)},
            })
        messages = [
            {"role": "system", "content": "只返回 JSON。你不能生成图像。"},
            {"role": "user", "content": content},
        ]
        model = self.settings.deepseek_vision_model if image is not None else self.settings.deepseek_text_model
        text = self._chat(messages, model)
        data = _parse_json(text)
        data["source"] = "deepseek"
        data["model"] = model
        data["raw_ok"] = True
        return data

    def suggest_color(self, image, local_advice: dict) -> dict:
        return local_advice

    def inpaint(self, image, labels, color_map=None):
        raise InpaintUnsupported(
            "DeepSeek 目前只支持看图与文本，不能生成修补像素。API 修补接口已保留，当前自动回退到本地模型。"
        )
