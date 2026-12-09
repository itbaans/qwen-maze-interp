"""Run the 13x13 difficulty benchmark on Modal (serverless GPU).

    modal run scripts/modal_qwen3_baseline.py
    modal run scripts/modal_qwen3_baseline.py --levels 3,4
    modal run scripts/modal_qwen3_baseline.py --sample

What runs where:
  locally   picking which mazes to run, and printing/saving results.
            Pure Python: no torch, no GPU, nothing to install but modal.
  remotely  the model load and generation, on GPU containers.

--max-tokens caps each reply (default 8192). Don't set it low: Qwen3-4B
reasons step by step before answering, and the first run here used 2048 --
every one of the 12 replies hit that cap mid-reasoning (~4,500 chars, ~70s at
~29 tok/s on an A10) and scored "no_final_answer", even on an easy maze where
it had already found the right route. That failure mode means the cap is too
low, not that the model can't solve the maze.

The model is ~8GB. The first run downloads it into a Modal Volume; later
runs mount that volume and skip the download. GPU time is billed only while
a container is alive, and containers stop `scaledown_window` seconds after
the last maze.
"""
from pathlib import Path

import modal

APP_NAME = "maze-lab-benchmark"
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

# load_base_model asks for bfloat16, so the GPU must be Ampere or newer --
# A10G, L4, A100, H100. A T4 (Turing) has no bf16 support. A10G is
# $1.10/hr on Modal; L4 ($0.80/hr) also fits a 4B model comfortably.
GPU = "A10G"

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "maze_lab"

app = modal.App(APP_NAME)

# Weights persist here between runs, so only the first run pays the download.
hf_cache = modal.Volume.from_name("maze-lab-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.51.0",   # Qwen3 support
        "accelerate>=1.0.0",      # for device_map="auto"
        "huggingface_hub>=0.25.0",
    )
    .env({"HF_HOME": "/cache/hf"})
    # Mounted at runtime rather than baked in, so editing a maze file doesn't
    # rebuild the image. /root is on sys.path in the container, so this
    # package imports as `maze_lab.*`.
    # Ship the source only. Without these, `uv sync`'s .venv (~200MB) and any
    # .git history would be uploaded on every run.
    .add_local_dir(PACKAGE, remote_path="/root/maze_lab",
                   ignore=["__pycache__", "**/__pycache__", "*.pyc"])
)


@app.cls(
    image=image,
    gpu=GPU,
    volumes={"/cache": hf_cache},
    timeout=60 * 60,
    # Every container stays billed this long after its last maze, so it
    # multiplies with max_containers: 300s x 4 containers was ~$0.37 of idle
    # A10 per run. 60s still reuses a warm container between back-to-back calls.
    scaledown_window=60,
    max_containers=2,       # 2 mazes at once; each container loads the model once
)
class Runner:
    @modal.enter()
    def load(self):
        """Once per container, before any maze."""
        from maze_lab.model_runner import load_model

        self.model, self.tok, _blocks = load_model(MODEL_ID)
        hf_cache.commit()   # persist the download for later runs

    @modal.method()
    def solve(self, level: int, seed: int, sample: bool = False,
              max_tokens: int = 8192, fmt: str = "plain") -> dict:
        import time

        from maze_lab.benchmark import score
        from maze_lab.difficulty import LEVEL_SPECS, analyse, build
        from maze_lab.model_runner import extract_final_answer, generate
        from maze_lab.prompts import MAZE_SYSTEM_PROMPT, maze_presentation_prompt

        maze = build(level, seed)
        st = analyse(maze)
        messages = [{"role": "system", "content": MAZE_SYSTEM_PROMPT},
                    {"role": "user", "content": maze_presentation_prompt(maze, fmt)}]

        t0 = time.time()
        reply = generate(self.model, self.tok, messages, sample=sample, cap=max_tokens)
        elapsed = time.time() - t0

        return {"level": level, "level_name": LEVEL_SPECS[level].name, "seed": seed, "fmt": fmt,
                "optimal_moves": st["moves"], "decision_pts": st["decision_pts"],
                "deepest_wrong_turn": st["deepest_wrong_turn"],
                "seconds": round(elapsed, 1), "reply": reply,
                **score(maze, reply, extract_final_answer)}


@app.local_entrypoint()
def main(levels: str = "1,2,3,4", sample: bool = False, max_tokens: int = 8192,
         fmt: str = "plain", out: str = "data/pilots/qwen3/modal.json"):
    """Fan the suite out over GPU containers, then print the same table the
    local benchmark prints."""
    import json
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from maze_lab import difficulty

    wanted = {int(x) for x in levels.split(",")}
    jobs = [(lvl, seed, sample, max_tokens, fmt)
            for lvl in sorted(difficulty.LEVELS) if lvl in wanted
            for seed in difficulty.LEVELS[lvl]]
    if not jobs:
        raise SystemExit(f"no mazes for levels {sorted(wanted)}; "
                         f"known levels are {sorted(difficulty.LEVELS)}")
    print(f"[modal] {len(jobs)} mazes on {GPU}, levels {sorted(wanted)}, "
          f"max_tokens={max_tokens}, fmt={fmt}")

    # Print each maze as it comes back instead of all at the end -- a full
    # run is over an hour, and silence made a preempted container look hung.
    results = []
    for r in Runner().solve.starmap(jobs):
        results.append(r)
        mark = "PASS" if r["solved"] else "FAIL"
        detail = ""
        if not r["solved"]:
            detail = f"  ({r['failure']}, {r['valid_prefix_len']} valid moves"
            detail += f", {r['dist_remaining']} from goal)" if r["dist_remaining"] is not None else ")"
        print(f"  L{r['level']} {r['level_name']:<10} seed={r['seed']:<4} "
              f"{r['optimal_moves']:>2}mv/{r['decision_pts']}dp  {mark}{detail}  {r['seconds']}s",
              flush=True)

    print("\n[modal] pass rate by level")
    for level in sorted({r["level"] for r in results}):
        got = [r for r in results if r["level"] == level]
        name = difficulty.LEVEL_SPECS[level].name
        print(f"  L{level} {name:<10} {sum(r['solved'] for r in got)}/{len(got)}")
    print(f"  overall    {sum(r['solved'] for r in results)}/{len(results)}")

    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))
    print(f"[modal] wrote {path}")
