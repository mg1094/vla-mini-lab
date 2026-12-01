# -*- coding: utf-8 -*-
"""把环境画面渲染成 PNG（零依赖，手写 PNG 编码）。

README 需要一张能一眼看懂的图：三块彩色方块 + 白色末端 + 运动轨迹。
"""
import struct
import zlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.env import COLORS, PickEnv          # noqa: E402
from src.policies import action_from          # noqa: E402

SCALE = 10          # 每个网格 10 像素
PAD = 24
W = H = 32


def px(buf, w, x, y, rgb):
    i = (y * w + x) * 3
    buf[i], buf[i + 1], buf[i + 2] = rgb


def draw_rect(buf, w, x0, y0, x1, y1, rgb):
    for y in range(y0, y1):
        for x in range(x0, x1):
            if 0 <= x < w and 0 <= y < len(buf) // (w * 3):
                px(buf, w, x, y, rgb)


def render_episode(seed: int = 5, path: Path = None, mode: str = "vla") -> Path:
    env = PickEnv(seed)
    obs = env.reset()

    Wpx = W * SCALE + PAD * 2
    Hpx = H * SCALE + PAD * 2 + 40          # 顶部留标题栏
    buf = [248] * (Wpx * Hpx * 3)           # 浅灰背景

    # 画布背景（白色桌面）
    draw_rect(buf, Wpx, PAD, PAD + 40, PAD + W * SCALE, PAD + 40 + H * SCALE, (255, 255, 255))
    # 网格线
    for gx in range(W + 1):
        for gy in range(H * SCALE + 40):
            x = PAD + gx * SCALE
            if x < Wpx:
                px(buf, Wpx, x, PAD + gy, (236, 236, 236))
    for gy in range(H + 1):
        for gx in range(W * SCALE):
            y = PAD + 40 + gy * SCALE
            px(buf, Wpx, PAD + gx, y, (236, 236, 236))

    # 方块（半径 2 的实心圆 → 近似方块）
    for name, (bx, by) in env.blocks.items():
        r, g, b = COLORS[name]
        cx, cy = PAD + bx * SCALE + SCALE // 2, PAD + 40 + by * SCALE + SCALE // 2
        rad = 2 * SCALE
        for yy in range(cy - rad, cy + rad + 1):
            for xx in range(cx - rad, cx + rad + 1):
                if (xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad and 0 <= xx < Wpx and 0 <= yy < Hpx:
                    px(buf, Wpx, xx, yy, (r, g, b))

    # 轨迹 + 末端
    trail = []
    from src.policies import action_vision_only
    for _ in range(40):
        if mode == "vla":
            a = action_from(obs["instruction"], obs["image"])
        else:
            a = action_vision_only(obs["image"], (0, 0))
        trail.append(env.ee)
        obs, succ, done = env.step(a)
        if done:
            break
    for (tx, ty) in trail:
        cx, cy = PAD + int(tx * SCALE) + SCALE // 2, PAD + 40 + int(ty * SCALE) + SCALE // 2
        for d in range(-1, 2):
            for e in range(-1, 2):
                if 0 <= cx + d < Wpx and 0 <= cy + e < Hpx:
                    px(buf, Wpx, cx + d, cy + e, (60, 90, 160))

    ex, ey = env.ee
    cx, cy = PAD + int(ex * SCALE) + SCALE // 2, PAD + 40 + int(ey * SCALE) + SCALE // 2
    rad = SCALE + 2
    for yy in range(cy - rad, cy + rad + 1):
        for xx in range(cx - rad, cx + rad + 1):
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            if d2 <= rad * rad and 0 <= xx < Wpx and 0 <= yy < Hpx:
                px(buf, Wpx, xx, yy, (255, 255, 255) if d2 > (rad - 2) ** 2 else (40, 40, 40))

    path = path or (ROOT / "docs" / "demo.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, Wpx, Hpx, buf)
    return path


def write_png(path: Path, w: int, h: int, rgb: list[int]) -> None:
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(rgb[y * w * 3:(y + 1) * w * 3])

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def compose_side_by_side(paths: list[Path], out: Path, gap: int = 20) -> None:
    """把多张图横向拼成一张（PNG 解码 → 拼 → 编码）。"""
    imgs = [_read_png(p) for p in paths]
    w = sum(i[0] for i in imgs) + gap * (len(imgs) - 1)
    h = max(i[1] for i in imgs)
    buf = [245] * (w * h * 3)
    ox = 0
    for (iw, ih, px) in imgs:
        for y in range(ih):
            for x in range(iw):
                si = (y * iw + x) * 3
                di = (y * w + (ox + x)) * 3
                buf[di:di + 3] = px[si:si + 3]
        ox += iw + gap
    write_png(out, w, h, buf)


def _read_png(path: Path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    i, w, h, idat = 8, 0, 0, b""
    while i < len(data):
        ln = struct.unpack(">I", data[i:i + 4])[0]
        tag = data[i + 4:i + 8]
        body = data[i + 8:i + 8 + ln]
        if tag == b"IHDR":
            w, h = struct.unpack(">II", body[:8])
        elif tag == b"IDAT":
            idat += body
        i += 12 + ln
    raw = zlib.decompress(idat)
    px = [0] * (w * h * 3)
    stride = w * 3
    for y in range(h):
        base = y * (stride + 1)
        assert raw[base] == 0
        px[y * stride:(y + 1) * stride] = raw[base + 1:base + 1 + stride]
    return w, h, px


if __name__ == "__main__":
    d = ROOT / "docs"
    a = render_episode(5, d / "_vla.png", "vla")
    b = render_episode(5, d / "_vis.png", "vision")
    out = d / "demo_compare.png"
    compose_side_by_side([a, b], out)
    a.unlink(); b.unlink()
    render_episode(5, d / "demo.png", "vla")
    print("生成", out, out.stat().st_size, "bytes")
