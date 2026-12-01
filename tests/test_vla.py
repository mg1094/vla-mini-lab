"""核心逻辑单测：python -m unittest discover -s tests -v"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.env import MAX_STEPS, STEP_SIZE, SUCCESS_RADIUS, PickEnv      # noqa: E402
from src.policies import action_from, action_vision_only, rollout      # noqa: E402
from src.tasks import color_from_instruction, locate_color, locate_ee  # noqa: E402


class TestEnv(unittest.TestCase):
    def test_reset_places_three_blocks(self):
        env = PickEnv(0)
        env.reset()
        self.assertEqual(len(env.blocks), 3)

    def test_action_is_clipped(self):
        env = PickEnv(0)
        env.reset()
        before = env.ee
        env.step((100.0, 0.0))
        moved = abs(env.ee[0] - before[0]) + abs(env.ee[1] - before[1])
        self.assertLessEqual(moved, STEP_SIZE + 1e-6)

    def test_oracle_reaches_target(self):
        env = PickEnv(3)
        env.reset()
        from src.data import oracle_action
        for _ in range(MAX_STEPS):
            _, succ, done = env.step(oracle_action(env))
            if succ:
                break
        self.assertTrue(succ)


class TestLanguageGrounding(unittest.TestCase):
    def test_parse_colors(self):
        self.assertEqual(color_from_instruction("把红色方块推过去"), "red")
        self.assertEqual(color_from_instruction("把绿色方块推过去"), "green")
        self.assertEqual(color_from_instruction("把蓝色方块推过去"), "blue")

    def test_vague_instruction(self):
        self.assertIsNone(color_from_instruction("把目标物体推过去"))

    def test_locate_ee(self):
        env = PickEnv(0)
        obs = env.reset()
        p = locate_ee(obs["image"])
        self.assertIsNotNone(p)
        self.assertAlmostEqual(p[0], obs["ee"][0], delta=1.5)


class TestPolicies(unittest.TestCase):
    def test_vla_beats_vision_only(self):
        """核心断言：带语言的策略必须显著优于忽略语言的策略。"""
        vla = rollout(lambda i, m: action_from(i, m), 40)
        vis = rollout(lambda i, m: action_vision_only(m, (0, 0)), 40)
        self.assertGreater(vla["success_rate"], vis["success_rate"] + 0.3)

    def test_vla_beats_random(self):
        import random
        rnd = random.Random(1)
        vla = rollout(lambda i, m: action_from(i, m), 40)
        rand = rollout(lambda i, m: (rnd.uniform(-1, 1), rnd.uniform(-1, 1)), 40)
        self.assertGreater(vla["success_rate"], rand["success_rate"] + 0.3)

    def test_position_attainable(self):
        """到达半径要合理：太大任务无意义，太小策略打不准。"""
        self.assertLess(SUCCESS_RADIUS, STEP_SIZE * 2)


if __name__ == "__main__":
    unittest.main()
