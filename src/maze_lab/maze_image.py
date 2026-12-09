"""Render a Maze as a picture, for the image-input benchmark runs.

Walls filled, floor open, S and E labelled, with row and column numbers
down the left and across the top.

The numbers were added after a first pilot: on unlabelled images Qwen3.5-4B
called a 13x13 maze "15x15", and placed S at (0,0) when it is at (1,1) --
it read past the wall border and started counting from the first open cell,
which shifted every later coordinate. It then walked into a wall within 3-8
moves on all three easy mazes. The numbers pin down the grid size and the
origin, which is what it was getting wrong.

They are a genuine asymmetry with the text runs, which get no such aid, so
`labels=False` keeps the original unlabelled rendering for comparison.

Deterministic: the same maze always renders to the same bytes, so the
container's copy of an image matches the one saved for the viewer.
"""
from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont

CELL = 40          # pixels per maze cell -> a 13x13 maze is 520x520
WALL = (38, 42, 49)
FLOOR = (255, 255, 255)
LINE = (208, 208, 204)
START = (26, 158, 95)
GOAL = (216, 68, 60)
LABEL = (255, 255, 255)


def _font(size: int):
    """A real TTF if the box has one, else PIL's bitmap default (which
    ignores size, hence the separate scaling of the fallback)."""
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                 "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render(maze, cell: int = CELL, labels: bool = True) -> Image.Image:
    rows, cols = len(maze.grid), len(maze.grid[0])
    pad = int(cell * 0.8) if labels else 0        # gutter holding the numbers
    img = Image.new("RGB", (pad + cols * cell, pad + rows * cell), FLOOR)
    d = ImageDraw.Draw(img)
    x0 = lambda c: pad + c * cell
    y0 = lambda r: pad + r * cell

    for r in range(rows):
        for c in range(cols):
            if maze.grid[r][c] == "#":
                d.rectangle([x0(c), y0(r), x0(c) + cell - 1, y0(r) + cell - 1], fill=WALL)

    for i in range(rows + 1):
        d.line([(pad, y0(i)), (x0(cols), y0(i))], fill=LINE)
    for i in range(cols + 1):
        d.line([(x0(i), pad), (x0(i), y0(rows))], fill=LINE)

    font = _font(int(cell * 0.6))
    for pos, colour, label in ((maze.start, START, "S"), (maze.goal, GOAL, "E")):
        r, c = pos
        d.rectangle([x0(c), y0(r), x0(c) + cell - 1, y0(r) + cell - 1], fill=colour)
        d.text((x0(c) + cell / 2, y0(r) + cell / 2), label, fill=LABEL, font=font, anchor="mm")

    if labels:
        small = _font(int(cell * 0.45))
        for c in range(cols):
            d.text((x0(c) + cell / 2, pad / 2), str(c), fill=WALL, font=small, anchor="mm")
        for r in range(rows):
            d.text((pad / 2, y0(r) + cell / 2), str(r), fill=WALL, font=small, anchor="mm")
    return img


def render_png(maze, cell: int = CELL, labels: bool = True) -> bytes:
    buf = io.BytesIO()
    render(maze, cell, labels).save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":   # write one PNG per benchmark maze, to eyeball them
    from pathlib import Path

    from .difficulty import LEVELS, build

    out = Path(__file__).resolve().parents[2] / "assets" / "mazes"
    out.mkdir(parents=True, exist_ok=True)
    for level, seeds in LEVELS.items():
        for seed in seeds:
            maze = build(level, seed)
            (out / f"L{level}_seed{seed}.png").write_bytes(render_png(maze))
            (out / f"L{level}_seed{seed}_plain.png").write_bytes(render_png(maze, labels=False))
    print(f"wrote {sum(len(s) for s in LEVELS.values())} images to {out}")
