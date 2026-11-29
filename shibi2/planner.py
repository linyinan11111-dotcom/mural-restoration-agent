# -*- coding: utf-8 -*-
"""Build a human-readable repair plan from local routing, optionally refined by API."""
from __future__ import annotations

from .legend import KEY_TO_NAME
from .restore import plan_from_labels


def local_plan_text(steps: list[dict], color_advice: dict) -> dict:
    lines = []
    for i, step in enumerate(steps, 1):
        lines.append(
            f"{i}. 对「{step['name']}」（约 {step['fraction']*100:.2f}% 像素）使用 {step['tool']}。{step.get('reason') or ''}"
        )
    if not lines:
        lines.append("当前没有需要自动修复的区域。可用画笔补充缺损后再规划。")
    color_line = (
        f"建议以强度 {color_advice.get('strength', 0.35):.2f} 做 Lab vibrance 色彩增强。"
        f"{color_advice.get('note') or ''} 对照片做数字增强，不是历史色彩还原。"
    )
    return {
        "source": "local",
        "evaluation": "按本机模型实测后的类型路由来排流程：先修裂缝和小坑，再处理污渍与缺失，最后按需做色彩增强。不使用被否的高强度扩散重绘。",
        "steps": [{"title": s["name"] + " → " + s["tool"], "detail": s.get("reason") or ""} for s in steps],
        "steps_text": lines,
        "color": {
            "apply": True,
            "strength": color_advice.get("strength", 0.35),
            "note": color_line,
        },
        "warnings": ["所有结果都是对照片做的数字修补或增强，不是历史原貌或文物定稿。"],
        "local_steps": steps,
    }


def merge_api_plan(local: dict, api: dict | None) -> dict:
    if not api:
        return local
    out = dict(local)
    out["source"] = "deepseek+local"
    if api.get("model"):
        out["model"] = api.get("model")
    if api.get("evaluation"):
        out["evaluation"] = str(api["evaluation"])
    if api.get("steps"):
        out["api_steps"] = api["steps"]
        # Keep local tool choices as the executable plan; show API text as advice.
        out["steps_text"] = [
            f"{i}. {item.get('title') or ''} {item.get('detail') or ''}".strip()
            for i, item in enumerate(api["steps"], 1)
        ] or local["steps_text"]
    if api.get("color"):
        color = dict(out["color"])
        raw = api["color"]
        if "apply" in raw:
            color["apply"] = bool(raw["apply"])
        if raw.get("strength") is not None:
            try:
                color["strength"] = max(0.0, min(0.7, float(raw["strength"])))
            except (TypeError, ValueError):
                pass
        if raw.get("note"):
            color["note"] = str(raw["note"])
        out["color"] = color
    if api.get("warnings"):
        out["warnings"] = list(dict.fromkeys(list(out.get("warnings") or []) + [str(w) for w in api["warnings"]]))
    out["api_evaluation"] = api.get("evaluation")
    return out


def build_plan(labels, available, color_advice, provider=None, image=None):
    steps = plan_from_labels(labels, available)
    local = local_plan_text(steps, color_advice)
    api_plan = None
    api_error = None
    if provider is not None and image is not None:
        try:
            api_plan = provider.plan_repair(image, labels, steps, color_advice)
        except Exception as exc:
            api_error = f"{type(exc).__name__}: API 规划失败，已改用本地流程建议。"
    plan = merge_api_plan(local, api_plan)
    if api_error:
        plan["api_error"] = api_error
        plan["warnings"] = list(plan.get("warnings") or []) + [api_error]
    return plan
