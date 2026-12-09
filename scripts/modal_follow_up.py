"""Run follow-up Qwen3.5-4B maze experiments on Modal.

Examples, from the repository root:

    modal run scripts/modal_follow_up.py --experiment minimal
    modal run scripts/modal_follow_up.py --experiment cells
    modal run scripts/modal_follow_up.py --experiment dimensions
    modal run scripts/modal_follow_up.py --experiment grounding
    modal run scripts/modal_follow_up.py --experiment all

Outputs are kept under ``data/follow_up``.
"""
import os
from pathlib import Path

import modal

APP_NAME = "maze-lab-experiments-" + os.environ.get("MAZE_RUN_TAG", "main")
MODEL_ID = "Qwen/Qwen3.5-4B"
GPU = "A10G"
ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "maze_lab"

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("maze-lab-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.4.0", "transformers", "accelerate>=1.0.0",
                 "torchvision", "pillow>=10.0.0", "huggingface_hub>=0.25.0")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(PACKAGE, remote_path="/root/maze_lab",
                   ignore=["__pycache__", "**/__pycache__", "*.pyc"])
)


@app.cls(image=image, gpu=GPU, volumes={"/cache": hf_cache}, timeout=60 * 60,
         scaledown_window=60, max_containers=6)
class ExperimentRunner:
    @modal.enter()
    def load(self):
        from maze_lab.mm_runner import load_model
        self.model, self.processor = load_model(MODEL_ID)
        hf_cache.commit()

    def _ask_image(self, picture, prompt: str, cap: int = 512,
                   system: str = "Answer the question about the maze image.") -> tuple[str, float]:
        import time
        from maze_lab.mm_runner import generate

        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": [
                        {"type": "image", "image": picture},
                        {"type": "text", "text": prompt},
                    ]}]
        started = time.time()
        reply = generate(self.model, self.processor, messages, cap=cap,
                         sample=False, think=False)
        return reply, round(time.time() - started, 1)

    @modal.method()
    def minimal(self, level: int, seed: int, mode: str) -> dict:
        import io
        import time
        from PIL import Image

        from maze_lab.benchmark import score
        from maze_lab.difficulty import LEVEL_SPECS, analyse, build
        from maze_lab.experiments import (MINIMAL_IMAGE_SYSTEM, MINIMAL_TEXT_SYSTEM,
                                          extract_unstructured_moves,
                                          minimal_image_prompt, minimal_text_prompt)
        from maze_lab.maze_image import render_png
        from maze_lab.mm_runner import generate

        maze = build(level, seed)
        stats = analyse(maze)
        if mode == "text":
            system = MINIMAL_TEXT_SYSTEM
            user = minimal_text_prompt(maze)
        elif mode == "image":
            system = MINIMAL_IMAGE_SYSTEM
            picture = Image.open(io.BytesIO(render_png(maze, labels=True))).convert("RGB")
            user = [{"type": "image", "image": picture},
                    {"type": "text", "text": minimal_image_prompt()}]
        else:
            raise ValueError(f"unknown mode {mode!r}")

        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        started = time.time()
        reply = generate(self.model, self.processor, messages, cap=512,
                         sample=False, think=False)
        elapsed = round(time.time() - started, 1)
        result = score(maze, reply, extract_unstructured_moves)
        return {"experiment": "minimal_prompt", "level": level,
                "level_name": LEVEL_SPECS[level].name, "seed": seed,
                "model": MODEL_ID, "mode": mode, "max_tokens": 512,
                "prompt_style": "minimal", "optimal_moves": stats["moves"],
                "decision_pts": stats["decision_pts"], "seconds": elapsed,
                "reply": reply, **result}

    @modal.method()
    def cells(self, level: int, seed: int) -> dict:
        import io
        from PIL import Image

        from maze_lab.difficulty import LEVEL_SPECS, build
        from maze_lab.experiments import (cell_lookup_prompt, cell_queries,
                                          score_cell_answers)
        from maze_lab.maze_image import render_png

        maze = build(level, seed)
        queries = cell_queries(maze, seed=level * 10_000 + seed)
        picture = Image.open(io.BytesIO(render_png(maze, labels=True))).convert("RGB")
        reply, elapsed = self._ask_image(picture, cell_lookup_prompt(queries), cap=128)
        return {"experiment": "cell_lookup", "level": level,
                "level_name": LEVEL_SPECS[level].name, "seed": seed,
                "model": MODEL_ID, "labels": True, "seconds": elapsed,
                "reply": reply, **score_cell_answers(maze, queries, reply)}

    @modal.method()
    def dimensions(self, size: int, labels: bool) -> dict:
        import io
        from PIL import Image

        from maze_lab.experiments import dimension_prompt, parse_dimensions
        from maze_lab.maze_generator import generate_maze
        from maze_lab.maze_image import render_png

        rooms = (size - 1) // 2
        maze = generate_maze(seed=size, rooms=rooms, target_moves=size * 3)
        picture = Image.open(io.BytesIO(render_png(maze, labels=labels))).convert("RGB")
        reply, elapsed = self._ask_image(picture, dimension_prompt(), cap=96)
        predicted = parse_dimensions(reply)
        return {"experiment": "grid_dimensions", "size": size,
                "expected": [size, size],
                "predicted": list(predicted) if predicted else None,
                "correct": predicted == (size, size), "labels": labels,
                "model": MODEL_ID, "seconds": elapsed, "reply": reply}

    @modal.method()
    def point(self, level: int, seed: int, target: tuple[int, int],
              description: str, labels: bool) -> dict:
        import io
        from PIL import Image

        from maze_lab.difficulty import LEVEL_SPECS, build
        from maze_lab.experiments import point_prompt, score_point
        from maze_lab.maze_image import render_png

        maze = build(level, seed)
        picture = Image.open(io.BytesIO(render_png(maze, labels=labels))).convert("RGB")
        reply, elapsed = self._ask_image(picture, point_prompt(description), cap=128)
        return {"experiment": "point_grounding", "level": level,
                "level_name": LEVEL_SPECS[level].name, "seed": seed,
                "description": description, "labels": labels,
                "model": MODEL_ID, "seconds": elapsed, "reply": reply,
                **score_point(maze, target, reply, labels=labels)}

    @modal.method()
    def point_path(self, level: int, seed: int, labels: bool = True) -> dict:
        import io
        from PIL import Image

        from maze_lab.difficulty import LEVEL_SPECS, build
        from maze_lab.experiments import path_point_prompt, score_point_path
        from maze_lab.maze_image import render_png

        maze = build(level, seed)
        picture = Image.open(io.BytesIO(render_png(maze, labels=labels))).convert("RGB")
        reply, elapsed = self._ask_image(
            picture, path_point_prompt(), cap=1024,
            system=("You are a visual grounding model. Return only the requested JSON "
                    "with normalized point_2d coordinates. Do not explain your answer."))
        return {"experiment": "point_path", "level": level,
                "level_name": LEVEL_SPECS[level].name, "seed": seed,
                "labels": labels, "model": MODEL_ID, "seconds": elapsed,
                "reply": reply, **score_point_path(maze, reply, labels=labels)}


def _write(path: Path, rows: list[dict]):
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2))
    print(f"wrote {len(rows)} records to {path}")


@app.local_entrypoint()
def main(experiment: str = "all"):
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from maze_lab.difficulty import LEVELS

    allowed = {"minimal", "cells", "dimensions", "grounding", "grounding-path", "all"}
    if experiment not in allowed:
        raise SystemExit(f"experiment must be one of {sorted(allowed)}")
    out = ROOT / "data" / "follow_up"
    runner = ExperimentRunner()

    if experiment in {"minimal", "all"}:
        base = [(level, seed) for level in sorted(LEVELS) for seed in LEVELS[level]]
        for mode in ("text", "image"):
            rows = list(runner.minimal.starmap([(level, seed, mode) for level, seed in base]))
            _write(out / f"qwen35_minimal_{mode}.json", rows)
            print(f"minimal {mode}: {sum(r['solved'] for r in rows)}/{len(rows)} solved")

    if experiment in {"cells", "all"}:
        jobs = [(level, seed) for level in sorted(LEVELS) for seed in LEVELS[level]]
        rows = list(runner.cells.starmap(jobs))
        _write(out / "qwen35_image_cell_lookup.json", rows)
        print(f"cell lookup: {sum(r['correct'] for r in rows)}/"
              f"{sum(r['total'] for r in rows)} cells")

    if experiment in {"dimensions", "all"}:
        jobs = [(size, labels) for size in (7, 9, 11, 13, 15)
                for labels in (False, True)]
        rows = list(runner.dimensions.starmap(jobs))
        _write(out / "qwen35_image_dimensions.json", rows)
        print(f"dimensions: {sum(r['correct'] for r in rows)}/{len(rows)} correct")

    if experiment in {"grounding", "all"}:
        # Pilot on the three easy mazes. S/E test visual pointing directly.
        # Requested coordinates test mapping a symbolic cell to image space.
        level = 1
        point_jobs = []
        from maze_lab.difficulty import build
        from maze_lab.experiments import cell_queries
        for seed in LEVELS[level]:
            maze = build(level, seed)
            point_jobs += [(level, seed, maze.start, "the green S cell", False),
                           (level, seed, maze.goal, "the red E cell", False)]
            requested = [p for p in cell_queries(maze, seed=90_000 + seed)
                         if p not in {maze.start, maze.goal}][:4]
            for labels in (False, True):
                point_jobs += [(level, seed, pos, f"cell ({pos[0]},{pos[1]})", labels)
                               for pos in requested]
        point_rows = list(runner.point.starmap(point_jobs))
        _write(out / "qwen35_image_point_grounding_L1.json", point_rows)
        print(f"point grounding: {sum(r['correct'] for r in point_rows)}/"
              f"{len(point_rows)} points inside target cell")

    if experiment in {"grounding", "grounding-path", "all"}:
        level = 1
        path_rows = list(runner.point_path.starmap(
            [(level, seed, True) for seed in LEVELS[level]]))
        _write(out / "qwen35_image_point_path_vertices_L1.json", path_rows)
        print(f"point paths: {sum(r['exact_path'] for r in path_rows)}/"
              f"{len(path_rows)} exact")
