"""生成实验报告（reports/report.md）。"""
from __future__ import annotations

from pathlib import Path

from .report import REPORTS, run_all, to_markdown


def write_report() -> dict:
    res = run_all()
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "experiments.json").write_text(
        __import__("json").dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    md = to_markdown(res)
    (REPORTS / "report.md").write_text(md, encoding="utf-8")
    print("报告已生成 -> reports/report.md")
    return res


if __name__ == "__main__":
    write_report()
