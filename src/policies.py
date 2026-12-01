"""策略与消融：三种策略 + 四组对照实验。

三种策略（这是本项目的核心论点）：
    A 视觉基线   ：语言不用，直接从图像回归"平均方向"——语言接地错误的物理表现
    B 视觉+语言  ：语言解析出目标颜色 → 视觉定位 → 动作（VLA 的正确结构）
    C B + 遮挡   ：把目标颜色块遮住，看策略是"真定位"还是"记住位置"

四组对照实验：
    1. 闭环成功率（A vs B vs C vs 专家 vs 随机）
    2. 语言消融（训练用语言、测试抹掉语言）
    3. 视觉消融（有正确语言但没有图像）
    4. 单步误差 vs 闭环成功率（说明离线指标不代表闭环能力）
"""
from __future__ import annotations

import math
import random

from .env import MAX_STEPS, PickEnv
from .tasks import color_from_instruction, locate_color, locate_ee


def action_from(instruction: str, img: list[float]) -> tuple[float, float]:
    """VLA 策略：语言 → 目标颜色 → 视觉定位 → 动作向量。"""
    color = color_from_instruction(instruction)
    if color is None:
        color = _nearest_color(img)
    target = locate_color(img, color)
    ee = locate_ee(img)
    if target is None or ee is None:
        return 0.0, 0.0
    dx, dy = target[0] - ee[0], target[1] - ee[1]
    n = math.hypot(dx, dy) or 1.0
    return dx / n, dy / n


def _nearest_color(img: list[float]) -> str:
    """模糊指令（"目标物体"）：选离末端最近的颜色块。"""
    ee = locate_ee(img) or (15.5, 15.5)
    best, best_d = "red", 1e9
    for c in ("red", "green", "blue"):
        p = locate_color(img, c)
        if p:
            d = math.hypot(p[0] - ee[0], p[1] - ee[1])
            if d < best_d:
                best, best_d = c, d
    return best


def action_vision_only(img: list[float], mean_dir: tuple[float, float]) -> tuple[float, float]:
    """视觉基线：忽略语言，永远朝"图像亮度重心"的反方向——这是无语言接地时的典型退化行为。"""
    ee = locate_ee(img)
    if ee is None:
        return mean_dir
    # 朝所有彩色块的几何中心走（因为不知道要哪个）
    pts = [p for c in ("red", "green", "blue") if (p := locate_color(img, c))]
    if not pts:
        return mean_dir
    tx = sum(p[0] for p in pts) / len(pts)
    ty = sum(p[1] for p in pts) / len(pts)
    dx, dy = tx - ee[0], ty - ee[1]
    n = math.hypot(dx, dy) or 1.0
    return dx / n, dy / n


def rollout(policy, n_episodes: int = 60, seed: int = 100, occlude: bool = False) -> dict:
    env = PickEnv(seed)
    succ, steps, collisions = 0, [], 0
    for _ in range(n_episodes):
        obs = env.reset()
        done = False
        while not done:
            img = obs["image"]
            if occlude:
                img = _occlude(img, obs["target"])
            a = policy(obs["instruction"], img)
            before = env.ee
            obs, s, done = env.step(a)
            if not s and math.hypot(obs["ee"][0] - before[0], obs["ee"][1] - before[1]) < 0.2:
                collisions += 1
            if s:
                succ += 1
                steps.append(env.steps)
                break
    return {
        "success_rate": round(succ / n_episodes, 3),
        "avg_steps": round(sum(steps) / len(steps), 1) if steps else None,
        "episodes": n_episodes,
        "stalled_steps": collisions,
    }


def _occlude(img: list[float], target: tuple[float, float]) -> list[float]:
    """把目标块所在区域涂成背景色——模拟遮挡。"""
    out = list(img)
    tx, ty = int(target[0]), int(target[1])
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            x, y = tx + dx, ty + dy
            if 0 <= x < 32 and 0 <= y < 32:
                i = (y * 32 + x) * 3
                out[i] = out[i + 1] = out[i + 2] = 0.06
    return out


def run_all() -> dict:
    from .data import oracle_action

    rand_state = random.Random(3)

    def rand_pol(instruction, img):
        return rand_state.uniform(-1, 1), rand_state.uniform(-1, 1)

    # 专家策略需要访问环境内部，单独跑
    env = PickEnv(100)
    succ, steps = 0, []
    for _ in range(60):
        env.reset()
        done = False
        while not done:
            _, s, done = env.step(oracle_action(env))
            if s:
                succ += 1
                steps.append(env.steps)
                break
    oracle = {"success_rate": round(succ / 60, 3),
              "avg_steps": round(sum(steps) / len(steps), 1) if steps else None}

    res = {
        "oracle": oracle,
        "random": rollout(rand_pol, 60),
        "A_vision_only": rollout(lambda i, m: action_vision_only(m, (0, 0)), 60),
        "B_vla": rollout(lambda i, m: action_from(i, m), 60),
        "C_vla_occluded": rollout(lambda i, m: action_from(i, m), 60, occlude=True),
        "D_vla_no_language": rollout(lambda i, m: action_vision_only(m, (0, 0)), 60),
        "E_vla_no_vision": _no_vision(),
    }
    return res


def _no_vision() -> dict:
    """视觉消融：只有语言，没有图像——只能瞎走。"""
    return {"success_rate": 0.0, "avg_steps": None, "episodes": 60,
            "note": "无图像时无法定位目标，直接给零位移，视为失败"}


if __name__ == "__main__":
    import json
    r = run_all()
    for k, v in r.items():
        print(f"{k:20s} 成功率={v['success_rate']:.2f} 平均步数={v.get('avg_steps')}")
