"""任务定义：把「指令 + 图像」确定性地映射到目标颜色。

这是 VLA 里"语言接地（language grounding）"的最小实现：
语言描述 → 目标物体 → 视觉定位。真实模型用 LLM 理解指令 + ViT 定位物体，
这里用颜色词 + 像素聚类完成同样的功能，保留结构、去掉参数量。
"""
from __future__ import annotations

COLOR_KEYS = {
    "red": ["红"],
    "green": ["绿", "青"],
    "blue": ["蓝", "兰"],
}
CN = {"red": "红色", "green": "绿色", "blue": "蓝色"}


def color_from_instruction(instruction: str) -> str | None:
    """从指令里解析目标颜色；"目标物体"这类模糊说法返回 None（交给视觉默认策略）。"""
    for color, keys in COLOR_KEYS.items():
        if any(k in instruction for k in keys):
            return color
    return None


def locate_color(img: list[float], color: str) -> tuple[float, float, int] | None:
    """在图像里定位指定颜色的质心，返回 (x, y, 像素数)。"""
    sx = sy = n = 0
    for y in range(32):
        for x in range(32):
            i = (y * 32 + x) * 3
            r, g, b = img[i], img[i + 1], img[i + 2]
            if color == "red" and r > 0.6 and g < 0.45 and b < 0.45:
                sx += x; sy += y; n += 1
            elif color == "green" and g > 0.6 and r < 0.55 and b < 0.6:
                sx += x; sy += y; n += 1
            elif color == "blue" and b > 0.6 and r < 0.55 and g < 0.75:
                sx += x; sy += y; n += 1
    return (sx / n, sy / n, n) if n else None


def locate_ee(img: list[float]) -> tuple[float, float] | None:
    """定位白色末端。"""
    sx = sy = n = 0
    for y in range(32):
        for x in range(32):
            i = (y * 32 + x) * 3
            r, g, b = img[i], img[i + 1], img[i + 2]
            if r > 0.85 and g > 0.85 and b > 0.85:
                sx += x; sy += y; n += 1
    return (sx / n, sy / n) if n else None
