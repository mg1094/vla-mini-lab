"""命令行入口。

    python -m src.cli run      # 全量实验 + 报告
    python -m src.cli demo     # 跑一回合看过程
    python -m src.cli env      # 看环境长什么样
    python -m src.cli data     # 采集数据并统计
"""
from __future__ import annotations

import argparse

from . import report


def cmd_run(_a):
    from .evaluate import write_report
    res = write_report()
    for k, v in res.items():
        if k.startswith("_"):
            continue
        print(f"  {k:20s} 成功率={v['success_rate']:.0%} 平均步数={v.get('avg_steps')}")


def cmd_demo(_a):
    report.demo()


def cmd_env(_a):
    from .env import PickEnv
    env = PickEnv(seed=5)
    obs = env.reset()
    print(f"指令：{obs['instruction']}")
    print(report.render_ascii(obs["image"]))


def cmd_data(_a):
    from .data import augment, collect
    import random
    rows = collect(60, seed=1)
    aug = augment(rows, random.Random(7))
    print(f"原始样本 {len(rows)} 条，镜像增强后 {len(aug)} 条")
    print(f"图像维度 {len(rows[0]['image'])}，动作维度 {len(rows[0]['action'])}")
    ins = {}
    for r in rows:
        ins[r["instruction"]] = ins.get(r["instruction"], 0) + 1
    print("指令分布：")
    for k, v in sorted(ins.items(), key=lambda t: -t[1]):
        print(f"  {k:20s} {v}")


def main():
    ap = argparse.ArgumentParser(prog="vla-mini-lab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="全量实验 + 报告").set_defaults(func=cmd_run)
    sub.add_parser("demo", help="跑一回合").set_defaults(func=cmd_demo)
    sub.add_parser("env", help="打印环境图像").set_defaults(func=cmd_env)
    sub.add_parser("data", help="数据统计").set_defaults(func=cmd_data)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
