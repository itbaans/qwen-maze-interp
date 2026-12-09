"""Embed benchmark data into the standalone HTML results viewer.

    python -m maze_lab.export_results
"""
from __future__ import annotations

import json
from pathlib import Path

from .difficulty import LEVEL_SPECS, LEVELS, analyse, build

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "web" / "results.html"
RUNS = ROOT / "data" / "benchmark"
_BEGIN, _END = "/* RESULTS:BEGIN */", "/* RESULTS:END */"


def _is_run(data) -> bool:
    return (isinstance(data, list) and data and isinstance(data[0], dict)
            and {"level", "seed", "reply", "solved"} <= data[0].keys())


def export(page: Path = PAGE, runs_dir: Path = RUNS) -> tuple[int, int]:
    runs = []
    for path in sorted(runs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime):
        data = json.loads(path.read_text())
        if _is_run(data):
            runs.append({"name": path.stem, "records": data})

    suite = {}
    for level, seeds in LEVELS.items():
        for seed in seeds:
            m = build(level, seed)
            st = analyse(m)
            suite[f"{level}:{seed}"] = {
                "level_name": LEVEL_SPECS[level].name, "grid": list(m.grid),
                "start": list(m.start), "goal": list(m.goal),
                "solution": st["solution"], "moves": st["moves"],
                "decision_pts": st["decision_pts"],
            }

    html = page.read_text()
    if _BEGIN not in html or _END not in html:
        raise SystemExit(f"{page} has no {_BEGIN} ... {_END} block to write into")
    head, rest = html.split(_BEGIN, 1)
    _old, tail = rest.split(_END, 1)
    body = "\nconst DATA = " + json.dumps({"suite": suite, "runs": runs}) + ";\n"
    page.write_text(head + _BEGIN + body + _END + tail)
    return len(runs), sum(len(r["records"]) for r in runs)


if __name__ == "__main__":
    n_runs, n_records = export()
    print(f"wrote {n_runs} runs ({n_records} results) into {PAGE}")
