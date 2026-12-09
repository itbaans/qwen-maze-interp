"""Training-free hidden-state similarity analysis for Qwen3.5 maze images."""
from __future__ import annotations
import os
from pathlib import Path
import modal
APP_NAME = "maze-lab-internal-similarity-" + os.environ.get("MAZE_RUN_TAG", "main")
MODEL_ID = "Qwen/Qwen3.5-4B"
GPU = "A10G"
ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "maze_lab"
app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("maze-lab-hf-cache", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.4.0", "transformers", "accelerate>=1.0.0",
                 "torchvision", "pillow>=10.0.0", "huggingface_hub>=0.25.0")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(PACKAGE, remote_path="/root/maze_lab",
                   ignore=["__pycache__", "**/__pycache__", "*.pyc"]))

@app.cls(image=image, gpu=GPU, volumes={"/cache": hf_cache}, timeout=60 * 60,
         scaledown_window=120, max_containers=1)
class SimilarityRunner:
    @modal.enter()
    def load(self):
        from maze_lab.mm_runner import load_model
        self.model, self.processor = load_model(MODEL_ID)
        hf_cache.commit()

    def _inputs(self, maze, labels: bool):
        import io
        from PIL import Image
        from maze_lab.maze_image import render_png
        picture = Image.open(io.BytesIO(render_png(maze, labels=labels))).convert("RGB")
        prompt = ("Look at the maze image. Black cells are walls, white cells are open floor, "
                  "S is the start, and E is the goal. Describe the maze briefly.")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": picture}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True,
                                                  tokenize=False, enable_thinking=False)
        inputs = self.processor(text=[text], images=[picture], return_tensors="pt")
        inputs = {k: (v.to(self.model.device) if hasattr(v, "to") else v)
                  for k, v in inputs.items()}
        return picture, prompt, inputs

    @modal.method()
    def inspect(self, level: int = 1, seed: int = 0, labels: bool = True) -> dict:
        import torch
        from maze_lab.difficulty import build
        maze = build(level, seed)
        picture, prompt, inputs = self._inputs(maze, labels)
        with torch.inference_mode():
            out = self.model(**inputs, output_hidden_states=True, return_dict=True)
        ids = inputs["input_ids"][0]
        positions = torch.nonzero(ids == self.model.config.image_token_id).flatten().tolist()
        grid = inputs["image_grid_thw"][0].tolist()
        merge = int(self.model.config.vision_config.spatial_merge_size)
        text_model = self.model.model.language_model
        return {"model_class": type(self.model).__name__,
                "language_model_class": type(text_model).__name__,
                "image_size": list(picture.size), "input_length": int(ids.numel()),
                "image_grid_thw": grid, "spatial_merge_size": merge,
                "merged_grid": [int(grid[1]) // merge, int(grid[2]) // merge],
                "image_token_count": len(positions),
                "image_token_start": positions[0], "image_token_end": positions[-1] + 1,
                "contiguous": positions == list(range(positions[0], positions[-1] + 1)),
                "hidden_state_count": len(out.hidden_states),
                "hidden_shape": list(out.hidden_states[0].shape),
                "num_language_layers": len(text_model.layers),
                "layer_types": list(self.model.config.text_config.layer_types),
                "prompt": prompt}

    @modal.method()
    def analyze(self) -> dict:
        from maze_lab.internal_similarity import analyze_model
        return analyze_model(self.model, self.processor, self._inputs)

@app.local_entrypoint()
def main(out: str = "data/internal/architecture.json", experiment: str = "inspect"):
    import json
    runner = SimilarityRunner()
    result = (runner.inspect.remote() if experiment == "inspect"
              else runner.analyze.remote())
    path = Path(out); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2)); print(f"wrote {path}")
