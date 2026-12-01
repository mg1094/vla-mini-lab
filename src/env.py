"""迷你 2D 操作仿真环境：视觉-语言-动作（VLA）的最小可训练版本。

为什么自己写环境：
- 真实机器人数据拿不到，公开数据集动辄几十 GB；
- 这个环境 200 行就能生成「图像 + 语言指令 + 动作」三元组，
  足以把 VLA 的完整链路（视觉编码 → 语言条件 → 动作预测 → 闭环执行）跑通。

任务：桌面上有一块彩色方块，机械臂末端（2D）要移动到方块上。
- 语言指令决定目标颜色：「把红色方块推过去」→ 目标是红色方块
- 图像是一帧 32×32 的观测
- 动作是 2 维连续位移 (dx, dy)，取值范围 [-1, 1]

这对应真实 VLA 的结构：
    观测图像 → 视觉编码器 ┐
                          ├→ 融合 → 动作头 → 动作序列
    语言指令 → 文本编码器 ┘
"""
from __future__ import annotations

import math
import random

W = H = 32                 # 图像边长
COLORS = {"red": (220, 60, 60), "green": (60, 200, 90), "blue": (70, 110, 230)}
COLOR_NAMES = list(COLORS)
STEP_SIZE = 1.8            # 每个动作最多移动的像素
MAX_STEPS = 40             # 单回合最大步数
SUCCESS_RADIUS = 2.5       # 到达判定半径


class PickEnv:
    """2D 抓取环境。"""

    def __init__(self, seed: int | None = None):
        self.rnd = random.Random(seed)
        self.reset()

    def reset(self, instruction: str | None = None) -> dict:
        # 语言指令决定目标颜色：50% 用中文颜色词，50% 用"目标"这种模糊说法
        # 后者迫使模型依赖视觉定位，而不是只靠文字对齐
        self.target_color = self.rnd.choice(COLOR_NAMES)
        self.use_vague = self.rnd.random() < 0.5
        self.blocks = {}
        used = []
        for name in COLOR_NAMES:
            while True:
                p = (self.rnd.randint(5, W - 6), self.rnd.randint(5, H - 6))
                if all(abs(p[0] - q[0]) > 6 or abs(p[1] - q[1]) > 6 for q in used):
                    used.append(p)
                    self.blocks[name] = p
                    break
        self.ee = (self.rnd.randint(4, W - 5), self.rnd.randint(4, H - 5))
        self.steps = 0
        if instruction:
            self.instruction = instruction
        elif self.use_vague:
            self.instruction = "把目标物体推过去"
        else:
            self.instruction = f"把{self.cn(self.target_color)}方块推过去"
        return self.observe()

    @staticmethod
    def cn(color: str) -> str:
        return {"red": "红色", "green": "绿色", "blue": "蓝色"}[color]

    def target(self) -> tuple[int, int]:
        return self.blocks[self.target_color]

    def observe(self) -> dict:
        """返回 RGB 图像（展平成浮点列表）+ 指令 + 末端归一化坐标。"""
        pixels = [15] * (W * H * 3)
        for name, (bx, by) in self.blocks.items():
            r, g, b = COLORS[name]
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    x, y = bx + dx, by + dy
                    if 0 <= x < W and 0 <= y < H:
                        i = (y * W + x) * 3
                        pixels[i], pixels[i + 1], pixels[i + 2] = r, g, b
        ex, ey = int(round(self.ee[0])), int(round(self.ee[1]))
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                x, y = ex + dx, ey + dy
                if 0 <= x < W and 0 <= y < H:
                    i = (y * W + x) * 3
                    pixels[i], pixels[i + 1], pixels[i + 2] = 255, 255, 255
        return {
            "image": [v / 255.0 for v in pixels],
            "instruction": self.instruction,
            "ee": (self.ee[0], self.ee[1]),
            "target": self.target(),
        }

    def step(self, action: tuple[float, float]) -> tuple[dict, bool, bool]:
        dx, dy = action
        norm = math.hypot(dx, dy)
        if norm > 1.0:                      # 动作限幅，模拟真实机器人的速度约束
            dx, dy = dx / norm, dy / norm
        self.ee = (
            min(W - 1, max(0, self.ee[0] + dx * STEP_SIZE)),
            min(H - 1, max(0, self.ee[1] + dy * STEP_SIZE)),
        )
        self.steps += 1
        dist = math.hypot(self.ee[0] - self.blocks[self.target_color][0],
                          self.ee[1] - self.blocks[self.target_color][1])
        success = dist <= SUCCESS_RADIUS
        timeout = self.steps >= MAX_STEPS
        return self.observe(), success, timeout or success


def demo_gif_frames(n: int = 6) -> list[list[float]]:
    """给 README 用：跑一个策略，采几帧。"""
    env = PickEnv(seed=0)
    frames = [env.observe()["image"]]
    for _ in range(n):
        tx, ty = env.target()
        ex, ey = env.ee
        a = ((tx - ex), (ty - ey))
        obs, done, _ = env.step(a)
        frames.append(obs["image"])
        if done:
            break
    return frames


if __name__ == "__main__":
    env = PickEnv(seed=1)
    obs = env.reset()
    print("指令:", obs["instruction"], "| 目标:", obs["target"], "| 末端:", obs["ee"])
    for i in range(MAX_STEPS):
        tx, ty = env.target()
        ex, ey = env.ee
        obs, succ, done = env.step((tx - ex, ty - ey))
        if succ:
            print(f"第 {i+1} 步到达目标，末端={env.ee}")
            break
        if done:
            print("超时")
