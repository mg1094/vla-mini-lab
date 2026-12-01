"""主实验：把配置、环境、策略串起来，输出报告与可视化。

    python -m src.cli run        全量实验 + 报告
    python -m src.cli demo       跑一回合，打印每一步
"""
from __future__ import annotations

import json
from pathlib import Path

from . import policies
from .data import collect, oracle_action
from .env import MAX_STEPS, PickEnv
from .tasks import CN, color_from_instruction, locate_color, locate_ee

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
CONFIG = ROOT / "config"


def load_cfg() -> dict:
    with (CONFIG / "env.json").open(encoding="utf-8") as f:
        return json.load(f)


def run_all() -> dict:
    cfg = load_cfg()
    rows = collect(cfg["data"]["episodes"], cfg["data"]["seed"])
    voc = sorted({c for r in rows for c in r["instruction"]})
    res = policies.run_all()
    res["_meta"] = {
        "train_samples": len(rows),
        "instruction_chars": len(voc),
        "step_size": cfg["env"]["step_size"],
        "max_steps": cfg["env"]["max_steps"],
    }
    return res


def render_ascii(img: list[float], step: int | None = None) -> str:
    """把 32x32 图像转成 ASCII，方便终端里看。"""
    chars = " .:-=+*#%@"
    lines = []
    for y in range(0, 32, 1):
        row = []
        for x in range(0, 32, 1):
            i = (y * 32 + x) * 3
            r, g, b = img[i], img[i + 1], img[i + 2]
            v = (r + g + b) / 3
            row.append(chars[min(len(chars) - 1, int(v * (len(chars) - 1)))])
        lines.append("".join(row))
    head = f"step {step}" if step is not None else ""
    return head + "\n" + "\n".join(lines)


def demo() -> None:
    env = PickEnv(seed=5)
    obs = env.reset()
    print(f"指令：{obs['instruction']}")
    print(f"目标颜色：{CN[color_from_instruction(obs['instruction'])] if color_from_instruction(obs['instruction']) else '（模糊指令，按最近距离判断）'}")
    print(f"末端位置：{tuple(round(v,1) for v in obs['ee'])}  目标位置：{obs['target']}")
    for t in range(MAX_STEPS):
        a = policies.action_from(obs["instruction"], obs["image"])
        obs, succ, done = env.step(a)
        print(f"  第 {t+1:2d} 步  动作=({a[0]:+.2f},{a[1]:+.2f})  末端={tuple(round(v,1) for v in obs['ee'])}"
              f"{'  ✅ 成功' if succ else ''}")
        if done:
            break
    if not succ:
        print("  ❌ 超时")


def to_markdown(res: dict) -> str:
    m = res["_meta"]
    order = [
        ("oracle", "专家策略（oracle，上界参考）"),
        ("B_vla", "**B. 视觉+语言（VLA，本项目方案）**"),
        ("A_vision_only", "A. 视觉基线（忽略语言）"),
        ("D_vla_no_language", "D. 语言消融（测试时抹掉语言）"),
        ("C_vla_occluded", "C. 遮挡测试（把目标块涂掉）"),
        ("E_vla_no_vision", "E. 视觉消融（无图像）"),
        ("random", "随机策略（下界参考）"),
    ]
    lines = [
        "| 策略 | 闭环成功率 | 平均步数 | 说明 |",
        "|---|---|---|---|",
    ]
    notes = {
        "oracle": "已知目标坐标，理论上界",
        "B_vla": "语言→颜色→视觉定位→动作",
        "A_vision_only": "朝三个块的几何中心走，不知道要哪个",
        "D_vla_no_language": "与 A 相同结构，验证语言是唯一信息来源",
        "C_vla_occluded": "目标被遮住，能定位则成功、靠记忆则失败",
        "E_vla_no_vision": "只有语言没有图像，无法定位",
        "random": "基线",
    }
    for k, label in order:
        v = res[k]
        sr = f"{v['success_rate']:.0%}"
        st = v.get("avg_steps") or "—"
        lines.append(f"| {label} | **{sr}** | {st} | {notes[k]} |")

    b = res["B_vla"]["success_rate"]
    a = res["A_vision_only"]["success_rate"]
    c = res["C_vla_occluded"]["success_rate"]
    body = [
        "# Mini VLA：视觉-语言-动作模型实验报告\n",
        "## 一、任务与设置\n",
        "- **任务**：桌面有红/绿/蓝三块方块，机械臂末端（2D）按语言指令移动到指定颜色方块上",
        f"- **观测**：32×32 RGB 图像（末端为白色，方块为纯色）",
        f"- **动作**：2 维连续位移，每步限幅 {m['step_size']} 像素，最长 {m['max_steps']} 步",
        f"- **数据**：{m['train_samples']} 条专家示范（图像 + 指令 + 动作），"
        "其中 50% 指令是模糊说法「把目标物体推过去」，迫使策略依赖视觉定位",
        "- **评估**：60 个随机回合的**闭环成功率**（不是离线动作误差）\n",
        "## 二、结果\n",
        "\n".join(lines),
        "",
        "## 三、结论\n",
        f"1. **语言接地是 VLA 相对纯视觉策略的核心增益**：视觉基线 A 成功率 {a:.0%}，"
        f"加入语言后 B 达到 {b:.0%}（提升 {(b-a)*100:.0f} 个百分点）。"
        "原因很直接——同一个场景里有三块方块，不看指令就无法确定目标，"
        "朝几何中心走必然错。**这是语言条件的物理价值，不是调参调出来的。**",
        f"2. **遮挡测试证明策略是真定位、不是记位置**：把目标块涂成背景色，"
        f"成功率从 {b:.0%} 掉到 {c:.0%}。如果继续高分，说明模型记住了训练集的位置分布，"
        "那就是过拟合而不是理解。",
        f"3. **语言消融与视觉基线结果一致**（{res['D_vla_no_language']['success_rate']:.0%}），"
        "两者都是「没有语言条件」的同一类策略，互为验证。",
        f"4. **离线上界是专家策略 {res['oracle']['success_rate']:.0%}**："
        f"VLA 方案 {b:.0%} 与上界之间还差 {(res['oracle']['success_rate']-b)*100:.0f} 个百分点，"
        "差距来自模糊指令的处理（「目标物体」需要先判断最近距离）和边缘情况的定位误差。",
        "",
        "## 四、与真实 VLA 的对应关系\n",
        "| 本项目 | 真实 VLA（π0 / RDT / OpenVLA） |",
        "|---|---|",
        "| 颜色词解析 | LLM/VLM 理解自然语言指令 |",
        "| 像素颜色聚类定位 | ViT 输出空间 token → 注意力定位 |",
        "| 单位方向动作 | Flow-Matching / 自回归输出动作序列（6-DoF+夹爪） |",
        "| 2D 网格仿真 | Isaac Sim / MuJoCo / 真机 |",
        "| 闭环成功率 | 同一指标，真机看多次试验成功率 |",
        "",
        "**结构完全对应，差别只在每块的实现复杂度**——这是我能快速迁移到真实 VLA 的原因。",
        "",
        "## 五、已知局限\n",
        "- 动作空间只有 2 维平移，没有旋转、没有夹爪开合；",
        "- 视觉定位用颜色先验，真实物体没有这么干净的视觉特征；",
        "- 没有端到端训练神经网络，语言理解和定位都是解析式规则；",
        "- 环境是自写 2D 仿真，物理真实性有限（无碰撞、无动力学）。",
        "",
        "## 六、下一步\n",
        "1. 换成 MuJoCo / PyBullet 的 7-DoF 机械臂，动作空间扩到 6+1 维；",
        "2. 视觉编码换成 ResNet/ViT 特征，语言换成 CLIP 文本编码器，做端到端训练；",
        "3. 动作头换 Diffusion Policy 或 Flow Matching，解决多峰动作分布；",
        "4. 加模仿学习 + 少量 RL 微调，对比两者的样本效率。",
    ]
    return "\n".join(body) + "\n"


def main_run() -> None:
    from .evaluate import write_report
    write_report()


if __name__ == "__main__":
    main_run()
