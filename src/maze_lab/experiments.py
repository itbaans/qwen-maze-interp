"""Prompts and scoring for follow-up Qwen3.5 maze experiments.

These experiments separate three questions that were mixed together in the
original benchmark:

1. Does a less prescriptive prompt change the model's maze-solving response?
2. Can the model identify exact cells in a maze image?
3. Can the model identify the dimensions of an unlabelled maze image?

This module is pure Python. The Modal follow-up script handles model inference.
"""
from __future__ import annotations

import random
import re
import json

from .prompts import render_grid


MINIMAL_TEXT_SYSTEM = "You are solving a maze."
MINIMAL_IMAGE_SYSTEM = "You are solving a maze shown as an image."


def minimal_text_prompt(maze) -> str:
    return f"""Here is a maze:

{render_grid(maze, "spaced")}

# is a wall, . is open floor, S is the start, and E is the goal. You can move
up, down, left, or right.

Find me the path from S to E. Keep your response short."""


def minimal_image_prompt() -> str:
    return """Black cells are walls, white cells are open floor, S is the start,
and E is the goal. You can move up, down, left, or right.

Find me the path from S to E. Keep your response short."""


_MOVE_RUN = re.compile(r"(?<![A-Za-z])(?:[UDLR](?:[\s,;|>-]*)){2,}(?![A-Za-z])", re.I)
_QUOTED_MOVE = re.compile(r"[\"']([UDLR])[\"']", re.I)
_DIRECTION_WORD = re.compile(r"\b(?:up|down|left|right)\b", re.I)
_COORD = re.compile(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")


def extract_unstructured_moves(reply: str) -> str | None:
    """Extract the last sequence made only of U/D/L/R and separators.

    The minimal prompt deliberately requires no answer syntax. This permissive
    parser accepts compact strings (``RRDD``) and spaced lists (``R, R, D, D``)
    while ignoring ordinary prose. Keeping the last candidate mirrors the
    existing FINAL ANSWER extractor.
    """
    candidates = []
    for match in _MOVE_RUN.finditer(reply or ""):
        moves = "".join(c for c in match.group().upper() if c in "UDLR")
        if len(moves) >= 2:
            candidates.append(moves)
    if candidates:
        return candidates[-1]

    # The model sometimes returns a Python-like list: ['S', 'R', 'D', 'E'].
    quoted = "".join(_QUOTED_MOVE.findall(reply or "")).upper()
    if len(quoted) >= 2:
        return quoted

    # A coordinate trace is also a valid response to "find me the path". Split
    # at discontinuities, expand straight jumps, and take the longest chain.
    coords = [(int(r), int(c)) for r, c in _COORD.findall(reply or "")]
    chains: list[str] = []
    current = ""
    for a, b in zip(coords, coords[1:]):
        dr, dc = b[0] - a[0], b[1] - a[1]
        if dr == 0 and dc:
            step = "R" if dc > 0 else "L"
            current += step * abs(dc)
        elif dc == 0 and dr:
            step = "D" if dr > 0 else "U"
            current += step * abs(dr)
        elif a == b:
            continue
        else:
            if current:
                chains.append(current)
            current = ""
    if current:
        chains.append(current)
    if chains:
        return max(enumerate(chains), key=lambda item: (len(item[1]), item[0]))[1]

    # Finally accept prose such as "Right, right, down". This is deliberately
    # last because coordinate traces state the route more precisely.
    words = _DIRECTION_WORD.findall(reply or "")
    if len(words) >= 2:
        letter = {"up": "U", "down": "D", "left": "L", "right": "R"}
        return "".join(letter[word.lower()] for word in words)
    return None


CELL_NAMES = {"#": "WALL", ".": "FLOOR", "S": "START", "E": "GOAL"}


def cell_queries(maze, seed: int, count: int = 8) -> list[tuple[int, int]]:
    """Choose a balanced, deterministic set of cells for one maze image."""
    groups: dict[str, list[tuple[int, int]]] = {k: [] for k in CELL_NAMES}
    for r, row in enumerate(maze.grid):
        for c, char in enumerate(row):
            groups[char].append((r, c))

    rng = random.Random(seed)
    chosen = [maze.start, maze.goal]
    # Three walls and three floor cells plus S and E. Prefer interior walls so
    # the task cannot be passed by learning that the border is always a wall.
    inner_walls = [(r, c) for r, c in groups["#"]
                   if 0 < r < len(maze.grid) - 1 and 0 < c < len(maze.grid[0]) - 1]
    chosen += rng.sample(inner_walls, 3)
    chosen += rng.sample(groups["."], 3)
    chosen = chosen[:count]
    rng.shuffle(chosen)
    return chosen


def cell_lookup_prompt(queries: list[tuple[int, int]]) -> str:
    coords = ", ".join(f"({r},{c})" for r, c in queries)
    return f"""Look at the numbered maze grid in the image.

For each coordinate below, identify what is in that cell.
Coordinates: {coords}

Reply with one word per coordinate in the same order. Use only WALL, FLOOR,
START, or GOAL."""


def parse_cell_answers(reply: str, expected: int) -> list[str]:
    answers = re.findall(r"\b(?:WALL|FLOOR|START|GOAL)\b", reply or "", re.I)
    return [a.upper() for a in answers[:expected]]


def score_cell_answers(maze, queries, reply: str) -> dict:
    expected = [CELL_NAMES[maze.grid[r][c]] for r, c in queries]
    predicted = parse_cell_answers(reply, len(expected))
    comparisons = [i < len(predicted) and predicted[i] == answer
                   for i, answer in enumerate(expected)]
    return {"queries": [list(q) for q in queries], "expected": expected,
            "predicted": predicted, "correct": sum(comparisons),
            "total": len(expected), "all_correct": all(comparisons)}


def dimension_prompt() -> str:
    return """How many rows and columns of maze cells are in this image?
Count the wall border as part of the grid. Keep your response short."""


_DIM_X = re.compile(r"\b(\d{1,3})\s*(?:x|×|by)\s*(\d{1,3})\b", re.I)
_ROWS_COLS = re.compile(
    r"\b(\d{1,3})\s*rows?\b.{0,40}?\b(\d{1,3})\s*col(?:umn)?s?\b", re.I | re.S)


def parse_dimensions(reply: str) -> tuple[int, int] | None:
    for pattern in (_DIM_X, _ROWS_COLS):
        match = pattern.search(reply or "")
        if match:
            return int(match.group(1)), int(match.group(2))
    return None


# Qwen grounding outputs use image-relative coordinates normalized to 0-1000.
_POINT_RE = re.compile(
    r'["\']?point_2d["\']?\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*'
    r'(-?\d+(?:\.\d+)?)\s*\]', re.I)


def parse_grounding_points(reply: str) -> list[tuple[float, float]]:
    """Parse Qwen-style ``point_2d`` JSON, tolerating surrounding prose."""
    return [(float(x), float(y)) for x, y in _POINT_RE.findall(reply or "")]


def normalized_cell_center(maze, pos: tuple[int, int], *, cell: int = 40,
                           labels: bool = True) -> tuple[float, float]:
    """Ground-truth center of a rendered cell in Qwen's normalized space."""
    rows, cols = len(maze.grid), len(maze.grid[0])
    pad = int(cell * 0.8) if labels else 0
    width, height = pad + cols * cell, pad + rows * cell
    r, c = pos
    return ((pad + (c + 0.5) * cell) / width * 1000,
            (pad + (r + 0.5) * cell) / height * 1000)


def point_to_cell(maze, point: tuple[float, float], *, cell: int = 40,
                  labels: bool = True) -> tuple[int, int] | None:
    rows, cols = len(maze.grid), len(maze.grid[0])
    pad = int(cell * 0.8) if labels else 0
    width, height = pad + cols * cell, pad + rows * cell
    x, y = point
    px, py = x / 1000 * width, y / 1000 * height
    c, r = int((px - pad) // cell), int((py - pad) // cell)
    if 0 <= r < rows and 0 <= c < cols:
        return r, c
    return None


def point_prompt(description: str) -> str:
    return f"""Point to the center of {description} in the maze image.

Return only this JSON format:
[{{"point_2d": [x, y], "label": "{description}"}}]

Use coordinates normalized from 0 to 1000, where (0,0) is the top-left of
the full image and (1000,1000) is the bottom-right."""


def score_point(maze, target: tuple[int, int], reply: str, *, labels: bool) -> dict:
    points = parse_grounding_points(reply)
    point = points[0] if points else None
    predicted = point_to_cell(maze, point, labels=labels) if point else None
    center = normalized_cell_center(maze, target, labels=labels)
    error = None
    if point:
        # Express error in cell widths so labelled and unlabelled images compare.
        pad = int(40 * 0.8) if labels else 0
        width = pad + len(maze.grid[0]) * 40
        height = pad + len(maze.grid) * 40
        dx = (point[0] - center[0]) / 1000 * width / 40
        dy = (point[1] - center[1]) / 1000 * height / 40
        error = round((dx * dx + dy * dy) ** 0.5, 3)
    return {"target_cell": list(target), "expected_point": [round(v, 2) for v in center],
            "predicted_point": list(point) if point else None,
            "predicted_cell": list(predicted) if predicted else None,
            "correct": predicted == target, "error_cells": error}


def path_point_prompt() -> str:
    return """Trace the complete path from S to E in the maze image as a polyline.

Return a point at the center of S, every cell where the path turns, and E.
Keep the points in path order. Use this JSON format:
[{"point_2d": [x, y]}, {"point_2d": [x, y]}]

Use coordinates normalized from 0 to 1000, where (0,0) is the top-left of
the full image and (1000,1000) is the bottom-right. Return only the JSON.
Do not describe the path in words."""


def _solution_cells(maze) -> list[tuple[int, int]]:
    cells, pos = [maze.start], maze.start
    for move in maze.bfs_path_to_goal(maze.start):
        pos, valid = maze.step(pos, move)
        assert valid
        cells.append(pos)
    return cells


def score_point_path(maze, reply: str, *, labels: bool) -> dict:
    points = parse_grounding_points(reply)
    vertices = [point_to_cell(maze, p, labels=labels) for p in points]
    predicted = []
    structurally_valid = bool(vertices and vertices[0] is not None)
    if structurally_valid:
        predicted = [vertices[0]]
        for a, b in zip(vertices, vertices[1:]):
            if a is None or b is None:
                structurally_valid = False
                break
            dr, dc = b[0] - a[0], b[1] - a[1]
            if dr and dc or (dr == 0 and dc == 0):
                structurally_valid = False
                break
            steps = abs(dr) + abs(dc)
            sr = 0 if dr == 0 else (1 if dr > 0 else -1)
            sc = 0 if dc == 0 else (1 if dc > 0 else -1)
            predicted.extend((a[0] + sr * i, a[1] + sc * i)
                             for i in range(1, steps + 1))
    truth = _solution_cells(maze)
    valid_prefix = 0
    if predicted and predicted[0] == maze.start:
        valid_prefix = 1
        for previous, current in zip(predicted, predicted[1:]):
            if (previous is None or current is None or not maze.is_open(current)
                    or abs(previous[0] - current[0]) + abs(previous[1] - current[1]) != 1):
                break
            valid_prefix += 1
    return {"point_count": len(points),
            "predicted_vertices": [list(p) if p else None for p in vertices],
            "predicted_cells": [list(p) if p else None for p in predicted],
            "expected_cells": [list(p) for p in truth],
            "starts_at_s": bool(predicted and predicted[0] == maze.start),
            "ends_at_e": bool(predicted and predicted[-1] == maze.goal),
            "valid_prefix_cells": valid_prefix,
            "structurally_valid": structurally_valid,
            "exact_path": structurally_valid and predicted == truth}
