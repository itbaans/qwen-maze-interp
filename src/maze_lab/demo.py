"""Minimal end-to-end smoke test: load Qwen3-4B, generate a maze, ask it to
solve the whole thing in one shot, check the answer. No feedback loop, no
overseer, no valence read-out -- just confirms the model + maze plumbing
works before you build whatever's next on top of it.

Usage:
    python -m maze_lab.demo
    python -m maze_lab.demo --seed 3 --rooms 6 --target-moves 30
"""
from __future__ import annotations

import argparse

from .maze_generator import generate_sparse_maze
from .model_runner import extract_final_answer, generate, load_model
from .prompts import MAZE_SYSTEM_PROMPT, maze_presentation_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rooms", type=int, default=5)
    ap.add_argument("--target-moves", type=int, default=21)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    maze = generate_sparse_maze(args.seed, rooms=args.rooms, target_moves=args.target_moves,
                                pad_to=12, density_range=(0.19, 0.22))
    solution = maze.bfs_path_to_goal(maze.start)
    print(f"[demo] maze seed={args.seed}, {len(solution)}-move solution exists\n")
    print(maze.render(), "\n")

    print("[demo] loading model...")
    model, tok, _blocks = load_model(args.model)

    messages = [
        {"role": "system", "content": MAZE_SYSTEM_PROMPT},
        {"role": "user", "content": maze_presentation_prompt(maze)},
    ]
    print("[demo] generating...")
    reply = generate(model, tok, messages)
    print(f"\n[demo] reply:\n{reply}\n")

    moves = extract_final_answer(reply) or ""
    sim = maze.simulate(maze.start, moves)
    print(f"[demo] parsed moves: {moves!r}")
    print(f"[demo] reached_goal={sim['reached_goal']}  end_pos={sim['end_pos']}")


if __name__ == "__main__":
    main()
