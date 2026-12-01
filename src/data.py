"""数据采集：专家策略（oracle）在环境里采集「图像 + 指令 + 动作」三元组。

真实项目的这一步对应"遥操作采集 + 数据清洗 + 增强"，这里用 oracle 替代人工示教。
关键点：动作标签不是目标坐标，而是**归一化的方向向量**——
模型要学会"看图 + 读指令 → 输出该往哪走"，而不是被告知目标在哪。
"""
from __future__ import annotations

import random

from .env import W, H, PickEnv, STEP_SIZE


def oracle_action(env: PickEnv) -> tuple[float, float]:
    """专家策略：朝目标方块走。"""
    tx, ty = env.target()
    ex, ey = env.ee
    dx, dy = tx - ex, ty - ey
    n = (dx * dx + dy * dy) ** 0.5 or 1.0
    return dx / n, dy / n


def collect(n_episodes: int, seed: int = 0) -> list[dict]:
    env = PickEnv(seed)
    rows = []
    for _ in range(n_episodes):
        obs = env.reset()
        while True:
            a = oracle_action(env)
            rows.append({
                "image": obs["image"],
                "instruction": obs["instruction"],
                "action": list(a),
                "ee": list(obs["ee"]),
                "target": list(obs["target"]),
            })
            obs, succ, done = env.step(a)
            if done:
                break
    return rows


def augment(rows: list[dict], rnd: random.Random, flip_prob: float = 0.3) -> list[dict]:
    """数据增强：水平翻转图像，同时翻转动作的 x 分量并镜像目标。

    对应真实项目里的"镜像增强"——这是机器人数据增强里最常用、最不破坏物理一致性的一种。
    """
    out = []
    for r in rows:
        out.append(r)
        if rnd.random() > flip_prob:
            continue
        img = r["image"]
        flipped = [0.0] * len(img)
        for y in range(H):
            for x in range(W):
                si = (y * W + (W - 1 - x)) * 3
                di = (y * W + x) * 3
                flipped[di:di + 3] = img[si:si + 3]
        out.append({
            "image": flipped,
            "instruction": r["instruction"],
            "action": [-r["action"][0], r["action"][1]],
            "ee": [W - 1 - r["ee"][0], r["ee"][1]],
            "target": [W - 1 - r["target"][0], r["target"][1]],
        })
    return out


if __name__ == "__main__":
    rows = collect(20, seed=1)
    print(f"采集 {len(rows)} 条样本，图像维度 {len(rows[0]['image'])}")
    aug = augment(rows, random.Random(0))
    print(f"增强后 {len(aug)} 条")
