"""Core calculations and local report generation for hidden-state similarity."""
from __future__ import annotations


def analyze_model(model, processor, make_inputs):
    import itertools
    import torch
    import torch.nn.functional as F
    from .difficulty import LEVELS, build

    def weights_for(maze, width, height, gr, gc, labels):
        pad = 32 if labels else 0
        weights = torch.zeros(169, gr * gc, dtype=torch.float32, device=model.device)
        table = []
        for tr in range(gr):
            y1, y2 = tr * height / gr, (tr + 1) * height / gr
            for tc in range(gc):
                x1, x2 = tc * width / gc, (tc + 1) * width / gc
                ti, overlaps = tr * gc + tc, []
                for r in range(13):
                    cy1, cy2 = pad + r * 40, pad + (r + 1) * 40
                    oy = max(0.0, min(y2, cy2) - max(y1, cy1))
                    if oy == 0:
                        continue
                    for c in range(13):
                        cx1, cx2 = pad + c * 40, pad + (c + 1) * 40
                        area = oy * max(0.0, min(x2, cx2) - max(x1, cx1))
                        if area:
                            weights[r * 13 + c, ti] = area
                            overlaps.append([r, c, round(area / ((x2-x1)*(y2-y1)), 4)])
                table.append({"token": ti, "token_row": tr, "token_col": tc,
                              "overlaps": overlaps})
        weights /= weights.sum(1, keepdim=True).clamp_min(1e-8)
        return weights, table

    def pair_mean(x):
        n = len(x)
        return float(((x.sum(0).square().sum() - n) / (n * (n - 1))).item())

    def cross_mean(x, y):
        return float((x.sum(0) @ y.sum(0) / (len(x) * len(y))).item())

    jobs = [(level, seed) for level in sorted(LEVELS) for seed in LEVELS[level]]
    modes, mapping, heatmaps = {"labelled": [], "plain": []}, None, {}
    for labels in (True, False):
        mode = "labelled" if labels else "plain"
        for level, seed in jobs:
            maze = build(level, seed)
            picture, _, inputs = make_inputs(maze, labels)
            with torch.inference_mode():
                output = model(**inputs, output_hidden_states=True, return_dict=True)
            ids = inputs["input_ids"][0]
            positions = torch.nonzero(ids == model.config.image_token_id).flatten()
            thw = inputs["image_grid_thw"][0].tolist()
            merge = int(model.config.vision_config.spatial_merge_size)
            gr, gc = int(thw[1]) // merge, int(thw[2]) // merge
            if len(positions) != gr * gc:
                raise ValueError(f"visual token mismatch: {len(positions)} vs {gr}x{gc}")
            weights, table = weights_for(maze, picture.width, picture.height,
                                         gr, gc, labels)
            if mapping is None and labels and level == 1 and seed == 0:
                mapping = {"level": 1, "seed": 0, "labels": True,
                           "image_size": [picture.width, picture.height],
                           "token_grid": [gr, gc], "tokens": table}
            chars = [ch for row in maze.grid for ch in row]
            layer_cells = []
            for hidden in output.hidden_states:
                visual = hidden[0, positions, :].float()
                layer_cells.append(F.normalize(weights @ visual, dim=-1).cpu())
            modes[mode].append({"level": level, "seed": seed,
                                "chars": chars, "cells": layer_cells})
            if labels and level == 1 and seed == 0:
                query = 3 * 13 + 9
                heatmaps = {"query_cell": [3, 9], "maze_chars": chars, "layers": {}}
                for layer in (0, 8, 16, 24, 32):
                    cells = layer_cells[layer]
                    heatmaps["layers"][str(layer)] = [
                        round(float(v), 5) for v in (cells @ cells[query]).tolist()]
            del output
            torch.cuda.empty_cache()
            print(f"captured {mode} L{level} seed {seed}", flush=True)

    result = {"meta": {"model": "Qwen/Qwen3.5-4B", "hidden_states": 33,
                        "mazes_per_mode": len(jobs)},
              "mapping": mapping, "heatmaps": heatmaps, "modes": {}}
    for mode, records in modes.items():
        cell = {k: [] for k in ("wall_wall", "floor_floor", "wall_floor")}
        salient = {k: [] for k in ("start_start", "goal_goal", "start_goal")}
        coordinate = {k: [] for k in ("same_coordinate", "other_same_type")}
        distance = {k: [] for k in ("1", "2-3", "4-6", "7+")}
        char_codes = torch.tensor([[{"#": 0, ".": 1, "S": 2, "E": 3}[c]
                                    for c in rec["chars"]] for rec in records],
                                  device=model.device)
        rr = torch.arange(13, device=model.device).repeat_interleave(13)
        cc = torch.arange(13, device=model.device).repeat(13)
        manhattan = (rr[:,None]-rr[None,:]).abs() + (cc[:,None]-cc[None,:]).abs()
        upper = torch.triu(torch.ones(169,169,dtype=torch.bool,device=model.device),1)
        distance_masks = {"1": manhattan == 1,
                          "2-3": (manhattan >= 2) & (manhattan <= 3),
                          "4-6": (manhattan >= 4) & (manhattan <= 6),
                          "7+": manhattan >= 7}
        for layer in range(33):
            x = torch.stack([rec["cells"][layer] for rec in records]).to(model.device)
            per_cell = {k: [] for k in cell}
            starts, goals = [], []
            for ri in range(len(records)):
                walls, floors = x[ri][char_codes[ri] == 0], x[ri][char_codes[ri] == 1]
                per_cell["wall_wall"].append(pair_mean(walls))
                per_cell["floor_floor"].append(pair_mean(floors))
                per_cell["wall_floor"].append(cross_mean(walls, floors))
                starts.append(x[ri][char_codes[ri] == 2][0])
                goals.append(x[ri][char_codes[ri] == 3][0])
            for key in cell:
                cell[key].append(sum(per_cell[key]) / len(per_cell[key]))
            starts, goals = torch.stack(starts), torch.stack(goals)
            salient["start_start"].append(pair_mean(starts))
            salient["goal_goal"].append(pair_mean(goals))
            salient["start_goal"].append(cross_mean(starts, goals))

            exact_values, control_values = [], []
            for ai, bi in itertools.combinations(range(len(records)), 2):
                same = (char_codes[ai] == char_codes[bi]) & (char_codes[ai] < 2)
                exact_values.append((x[ai] * x[bi]).sum(-1)[same])
                controls = []
                for kind in (0, 1):
                    mask_a = same & (char_codes[ai] == kind)
                    mask_b = char_codes[bi] == kind
                    n = int(mask_b.sum())
                    sums = x[bi][mask_b].sum(0)
                    controls.append((x[ai][mask_a] *
                        ((sums[None,:] - x[bi][mask_a]) / (n - 1))).sum(-1))
                control_values.append(torch.cat(controls))
            coordinate["same_coordinate"].append(float(torch.cat(exact_values).mean()))
            coordinate["other_same_type"].append(float(torch.cat(control_values).mean()))

            bin_values = {k: [] for k in distance}
            for ri in range(len(records)):
                sim = x[ri] @ x[ri].T
                same_type = (char_codes[ri][:,None] == char_codes[ri][None,:]) & \
                            (char_codes[ri][:,None] < 2)
                for key, dmask in distance_masks.items():
                    bin_values[key].append(sim[upper & same_type & dmask])
            for key in distance:
                distance[key].append(float(torch.cat(bin_values[key]).mean()))
            del x
        result["modes"][mode] = {
            "cell_type": {k: [round(v, 6) for v in a] for k,a in cell.items()},
            "salient": {k: [round(v, 6) for v in a] for k,a in salient.items()},
            "coordinate": {k: [round(v, 6) for v in a] for k,a in coordinate.items()},
            "distance": {k: [round(v, 6) for v in a] for k,a in distance.items()}}
    return result
