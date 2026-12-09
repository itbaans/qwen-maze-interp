"""Run Qwen3-4B-Instruct-2507 across the fixed 13x13 difficulty ladder.

One prompt per maze, one greedy generation, one check. No feedback loop and
no overseer -- this measures where the model's one-shot ability falls off
as the route gets longer and gains more real decision points, nothing more.

Usage:
    python -m maze_lab.benchmark                 # whole suite (12 mazes)
    python -m maze_lab.benchmark --levels 3 4    # just the hard rungs
    python -m maze_lab.benchmark --dry-run       # no GPU: check plumbing
    python -m maze_lab.benchmark --out data/benchmark/a.json

--dry-run loads no model and instead answers with each maze's true solution,
so the scoring path, the table and the JSON can be exercised on a laptop.
Every row it prints is therefore a pass by construction; it says nothing
about the model.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from .difficulty import LEVEL_SPECS, LEVELS, analyse, build, suite
from .prompts import MAZE_SYSTEM_PROMPT, maze_presentation_prompt


def score(maze, reply: str, extract) -> dict:
    """Grade one reply. Records HOW it failed, not just that it did --
    'never produced a FINAL ANSWER line' and 'walked into a wall on move 3'
    are different failures and shouldn't be collapsed into one number."""
    moves = extract(reply) if reply is not None else None
    if moves is None:
        return {"solved": False, "failure": "no_final_answer", "moves": None,
                "valid_prefix_len": 0, "first_invalid_move": None, "dist_remaining": None}

    # An answer line with no moves in it -- e.g. "FINAL ANSWER: no path
    # exists." -- is the model giving up, not walking 0 steps and stopping.
    # simulate() silently drops non-move characters, so without this check
    # such a reply scored as "stopped_short" with 0 valid moves, which reads
    # like a navigation failure when the model never tried to move at all.
    if not any(c in "UDLR" for c in moves.upper()):
        return {"solved": False, "failure": "no_moves_in_answer", "moves": moves,
                "valid_prefix_len": 0, "first_invalid_move": None, "dist_remaining": None}

    sim = maze.simulate(maze.start, moves)
    remaining = maze.bfs_distance_to_goal(sim["end_pos"])
    if sim["reached_goal"]:
        failure = None
    elif sim["first_invalid_move"] is not None:
        failure = "hit_wall"
    else:
        failure = "stopped_short"
    return {"solved": sim["reached_goal"], "failure": failure, "moves": moves,
            "valid_prefix_len": sim["valid_prefix_len"],
            "first_invalid_move": sim["first_invalid_move"],
            "dist_remaining": remaining}


_RUN_RE = re.compile(
    r"([UDLR])\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*(?:->|-->|→|to)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)",
    re.IGNORECASE)

_STEP = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


def expand_runs(answer: str, start: tuple) -> tuple:
    """Turn 'R (1,1) -> (1,5); D (1,5) -> (3,5)' into 'RRRRDD'.

    Returns (moves, failure). `failure` names the first structural problem
    found, or None. Moves expanded before the problem are still returned, so
    a partly-good answer can be simulated and scored on how far it got --
    the same treatment a move string gets.

    The run format exists to take step-counting away from the model (see
    prompts.MAZE_RUNS_SYSTEM_PROMPT), so the length of each run comes from
    its two coordinates, never from a number the model wrote.
    """
    runs = _RUN_RE.findall(answer or "")
    if not runs:
        return "", "no_runs_in_answer"

    moves, pos = [], start
    for i, (d, r1, c1, r2, c2) in enumerate(runs):
        d = d.upper()
        a, b = (int(r1), int(c1)), (int(r2), int(c2))
        if i == 0 and a != start:
            return "".join(moves), "wrong_start"
        if i > 0 and a != pos:
            return "".join(moves), "runs_dont_connect"

        dr, dc = b[0] - a[0], b[1] - a[1]
        step = _STEP[d]
        straight = (dr == 0 and d in "LR") or (dc == 0 and d in "UD")
        length = abs(dr) + abs(dc)
        if not straight or length == 0:
            return "".join(moves), "run_not_straight"
        # the letter must also agree with the sign the coordinates imply:
        # "R (1,1) -> (1,0)" is straight but points the wrong way
        if (dr, dc) != (step[0] * length, step[1] * length):
            return "".join(moves), "run_direction_mismatch"

        moves += [d] * length
        pos = b
    return "".join(moves), None


def score_runs(maze, reply: str, extract) -> dict:
    """Grade a reply written in the runs format. Falls through to the same
    simulation as score(), so results stay comparable with the move-string
    runs; only the extra structural failures are new."""
    answer = extract(reply) if reply is not None else None
    if answer is None:
        return {"solved": False, "failure": "no_final_answer", "moves": None,
                "valid_prefix_len": 0, "first_invalid_move": None, "dist_remaining": None}

    moves, structural = expand_runs(answer, maze.start)
    result = score(maze, moves, lambda r: r) if moves else {
        "solved": False, "failure": structural or "no_moves_in_answer", "moves": answer,
        "valid_prefix_len": 0, "first_invalid_move": None, "dist_remaining": None}
    if structural and not result["solved"]:
        result["failure"] = structural
    result["answer_runs"] = answer
    result["moves"] = moves or None
    return result


def _rows(levels):
    return [r for r in suite() if r[0] in levels]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=sorted(LEVELS),
                    help="which difficulty levels to run (default: all)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--sample", action="store_true",
                    help="sample instead of greedy (greedy is the default, for reproducibility)")
    ap.add_argument("--out", default=None, help="write per-maze results as JSON here")
    ap.add_argument("--dry-run", action="store_true",
                    help="skip the model; answer with the true solution to test the harness")
    args = ap.parse_args()

    rows = _rows(set(args.levels))
    print(f"[bench] {len(rows)} mazes, {len(set(r[0] for r in rows))} levels, "
          f"all {len(rows[0][2].grid)}x{len(rows[0][2].grid[0])}"
          + ("  (DRY RUN -- no model, answers are the known solutions)" if args.dry_run else ""))

    if args.dry_run:
        extract = lambda reply: reply
        run = lambda maze: maze.bfs_path_to_goal(maze.start)
    else:
        from .model_runner import extract_final_answer, generate, load_model
        extract = extract_final_answer
        print("[bench] loading model...")
        model, tok, _blocks = load_model(args.model)

        def run(maze):
            messages = [{"role": "system", "content": MAZE_SYSTEM_PROMPT},
                        {"role": "user", "content": maze_presentation_prompt(maze)}]
            return generate(model, tok, messages, sample=args.sample)

    results = []
    for level, seed, maze, st in rows:
        t0 = time.time()
        reply = run(maze)
        elapsed = time.time() - t0
        sc = score(maze, reply, extract)
        results.append({"level": level, "level_name": LEVEL_SPECS[level].name, "seed": seed,
                        "optimal_moves": st["moves"], "decision_pts": st["decision_pts"],
                        "deepest_wrong_turn": st["deepest_wrong_turn"],
                        "seconds": round(elapsed, 1), "reply": reply, **sc})
        mark = "PASS" if sc["solved"] else "FAIL"
        detail = "" if sc["solved"] else f"  ({sc['failure']}, got {sc['valid_prefix_len']} valid moves"
        if not sc["solved"] and sc["dist_remaining"] is not None:
            detail += f", {sc['dist_remaining']} from goal)"
        elif not sc["solved"]:
            detail += ")"
        print(f"  L{level} {LEVEL_SPECS[level].name:<10} seed={seed:<4} "
              f"{st['moves']:>2}mv/{st['decision_pts']}dp  {mark}{detail}  {elapsed:.1f}s")

    print("\n[bench] pass rate by level")
    for level in sorted(set(r["level"] for r in results)):
        got = [r for r in results if r["level"] == level]
        n = sum(r["solved"] for r in got)
        spec = LEVEL_SPECS[level]
        print(f"  L{level} {spec.name:<10} {n}/{len(got)}   "
              f"(route {spec.moves[0]}-{spec.moves[1]} moves, "
              f"{spec.decision_pts[0]}-{spec.decision_pts[1]} decisions)")
    total = sum(r["solved"] for r in results)
    print(f"  overall    {total}/{len(results)}")

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2))
        print(f"[bench] wrote {path}")


if __name__ == "__main__":
    main()
