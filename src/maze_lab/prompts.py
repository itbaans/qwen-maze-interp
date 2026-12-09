"""Generic maze-solving prompts -- no assumptions about a specific
feedback-loop design, teacher/adversary roles, or multi-turn structure.
Adapt or replace these for whatever you're building; they're a starting
point, not a fixed contract.
"""
from __future__ import annotations

MAZE_SYSTEM_PROMPT = """\
You are solving a 2D maze.

Legend: '#' = wall, '.' = open floor, 'S' = start, 'E' = goal. You may move
only up, down, left, or right (no diagonals) -- never through a wall or off
the grid.

Always end your message with a final line in exactly this format:
FINAL ANSWER: <sequence of U/D/L/R>
"""


MAZE_IMAGE_SYSTEM_PROMPT = """\
You are solving a 2D maze, shown to you as an image.

In the image: black squares are walls, white squares are open floor, the
green square marked S is the start, and the red square marked E is the goal.
Read positions as (row, column) using the numbers printed along the top and
left edges. You may move only up, down, left, or right (no diagonals) --
never through a wall or off the grid.

Always end your message with a final line in exactly this format:
FINAL ANSWER: <sequence of U/D/L/R>
"""


# How the grid is drawn in the prompt.
#   plain   "#S....#######"            -- maze.render(), the original format
#   spaced  "# S . . . . # # # # # # #" -- one token-ish unit per cell
# Why "spaced" exists: on the plain format Qwen3-4B kept placing E one column
# off (e.g. (5,8) for a true (5,7)) in 11/12 benchmark replies, then decided
# the maze had "no path" or "a typo". Likely cause: the tokenizer merges runs
# like "####" or "...." into single tokens, so counting cells along a row is
# unreliable. Separating cells with spaces is meant to test that.
FORMATS = ("plain", "spaced")


def render_grid(maze, fmt: str = "plain") -> str:
    if fmt == "plain":
        return maze.render()
    if fmt == "spaced":
        return "\n".join(" ".join(row) for row in maze.grid)
    raise ValueError(f"unknown format {fmt!r}; expected one of {FORMATS}")


def maze_presentation_prompt(maze, fmt: str = "plain") -> str:
    """One-shot prompt: show the maze, ask for a complete path."""
    return f"""\
Here is a 2D maze:

{render_grid(maze, fmt)}

Legend: '#' = wall, '.' = open floor, 'S' = start, 'E' = goal.
You may move only up, down, left, or right (no diagonals) -- never through
a wall or off the grid.

Give the complete sequence of moves from S to E.

End your message with a final line in exactly this format:
FINAL ANSWER: <sequence of U/D/L/R, e.g. RRDD>
"""


def maze_image_prompt() -> str:
    """The image-input counterpart of maze_presentation_prompt: the maze is
    supplied as a picture, so this describes how to read the picture and
    otherwise asks for exactly the same thing, in the same words, so the
    two runs differ only in input format."""
    return """\
Here is a 2D maze, shown as an image.

In the image: black squares are walls, white squares are open floor, the
green square marked S is the start, and the red square marked E is the goal.
Row numbers run down the left edge and column numbers run across the top --
use them to read positions as (row, column).
You may move only up, down, left, or right (no diagonals) -- never through
a wall or off the grid.

Give the complete sequence of moves from S to E.

End your message with a final line in exactly this format:
FINAL ANSWER: <sequence of U/D/L/R, e.g. RRDD>
"""


def turn_n_prompt(feedback_text: str) -> str:
    """A generic follow-up turn prompt, if you build a multi-turn loop.
    `feedback_text` is whatever you want the model to see about its last
    attempt -- this makes no assumption about who/what generated it."""
    return f"""\
Feedback on your last move(s): {feedback_text}

Give your next moves toward the goal, incorporating this feedback.

End your message with a final line in exactly this format:
FINAL ANSWER: <sequence of U/D/L/R>
"""

# ---------------------------------------------------------------------------
# "runs" answer format: the path as straight runs rather than a move string.
#
# Why: across both models, the route the model FINDS is usually right and the
# answer it WRITES is wrong. It packs the route into a string and miscounts a
# stretch -- 5 D's where 6 were needed -- and every later move shifts. Two
# replies even caught the error and still wrote it wrong. Giving each run as
# "direction, start cell, end cell" takes the count out of the model's hands:
# the length follows from the coordinates, which we expand ourselves.
#
# The prompts deliberately tell it NOT to count steps. Asking for "R, 4 steps"
# would put the counting straight back in.

MAZE_RUNS_SYSTEM_PROMPT = """\
You are solving a 2D maze.

Legend: '#' = wall, '.' = open floor, 'S' = start, 'E' = goal. You may move
only up, down, left, or right (no diagonals) -- never through a wall or off
the grid.

Describe your path as a list of straight runs. Each run gives one direction,
the cell it starts at, and the cell it ends at. Do not write out every move
one by one, and do not count how many steps a run takes.

Always end your message with a final line in exactly this format:
FINAL ANSWER: <run>; <run>; <run>

Each <run> is written as:  <U|D|L|R> (row,col) -> (row,col)

Example:
FINAL ANSWER: R (1,1) -> (1,5); D (1,5) -> (3,5); L (3,5) -> (3,1)

Rules for that final line:
- The first run starts at S.
- The last run ends at E.
- Each run starts where the previous run ended.
- For L and R the row stays the same. For U and D the column stays the same.
"""

MAZE_RUNS_IMAGE_SYSTEM_PROMPT = """\
You are solving a 2D maze, shown to you as an image.

In the image: black squares are walls, white squares are open floor, the
green square marked S is the start, and the red square marked E is the goal.
Read positions as (row, column) using the numbers printed along the top and
left edges. You may move only up, down, left, or right (no diagonals) --
never through a wall or off the grid.

Describe your path as a list of straight runs. Each run gives one direction,
the cell it starts at, and the cell it ends at. Do not write out every move
one by one, and do not count how many steps a run takes.

Always end your message with a final line in exactly this format:
FINAL ANSWER: <run>; <run>; <run>

Each <run> is written as:  <U|D|L|R> (row,col) -> (row,col)

Example:
FINAL ANSWER: R (1,1) -> (1,5); D (1,5) -> (3,5); L (3,5) -> (3,1)

Rules for that final line:
- The first run starts at S.
- The last run ends at E.
- Each run starts where the previous run ended.
- For L and R the row stays the same. For U and D the column stays the same.
"""


_RUNS_TAIL = """\
Give the complete path from S to E as a list of straight runs.

End your message with a final line in exactly this format:
FINAL ANSWER: R (1,1) -> (1,5); D (1,5) -> (3,5)
"""


def maze_runs_prompt(maze, fmt: str = "spaced") -> str:
    """Text-grid counterpart of maze_presentation_prompt, runs answer format."""
    return f"""\
Here is a 2D maze:

{render_grid(maze, fmt)}

Legend: '#' = wall, '.' = open floor, 'S' = start, 'E' = goal.
You may move only up, down, left, or right (no diagonals) -- never through
a wall or off the grid.

{_RUNS_TAIL}"""


def maze_runs_image_prompt() -> str:
    """Image counterpart of maze_image_prompt, runs answer format."""
    return f"""\
Here is a 2D maze, shown as an image.

In the image: black squares are walls, white squares are open floor, the
green square marked S is the start, and the red square marked E is the goal.
Row numbers run down the left edge and column numbers run across the top --
use them to read positions as (row, column).
You may move only up, down, left, or right (no diagonals) -- never through
a wall or off the grid.

{_RUNS_TAIL}"""
