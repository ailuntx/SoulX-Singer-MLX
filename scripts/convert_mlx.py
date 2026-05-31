#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file


COMPONENTS = {
    "svs": "model.pt",
    "svc": "model-svc.pt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert SoulX-Singer checkpoints to MLX safetensors layout.")
    parser.add_argument("--source", required=True, help="Directory containing model.pt and model-svc.pt.")
    parser.add_argument("--output", required=True, help="Output model directory.")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    return parser.parse_args()


def tensor_dtype(precision: str) -> torch.dtype:
    if precision == "fp32":
        return torch.float32
    if precision == "bf16":
        return torch.bfloat16
    raise ValueError(f"unsupported precision: {precision}")


def convert_component(source_dir: Path, output_dir: Path, component: str, filename: str, precision: str) -> dict:
    checkpoint_path = source_dir / filename
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    dtype = tensor_dtype(precision)
    weights = {}
    skipped = []
    for key, value in state.items():
        if not torch.is_tensor(value):
            skipped.append(key)
            continue
        if value.is_floating_point():
            value = value.to(dtype)
        weights[key] = value.contiguous()

    component_dir = output_dir / component
    component_dir.mkdir(parents=True, exist_ok=True)
    save_file(weights, component_dir / "model.safetensors")
    numel = sum(int(v.numel()) for v in weights.values())
    return {
        "component": component,
        "source_file": filename,
        "tensor_count": len(weights),
        "skipped": skipped,
        "numel": numel,
    }


def copy_metadata(repo: Path, source_dir: Path, output_dir: Path) -> None:
    for name in ["README.md", "LICENSE"]:
        src = repo / name
        if src.exists():
            shutil.copy2(src, output_dir / f"upstream_{name}" if name == "README.md" else output_dir / name)
    for name in ["config.yaml"]:
        src = source_dir / name
        if src.exists():
            shutil.copy2(src, output_dir / name)
    local_cfg = repo / "soulxsinger" / "config" / "soulxsinger.yaml"
    if local_cfg.exists() and not (output_dir / "config.yaml").exists():
        shutil.copy2(local_cfg, output_dir / "config.yaml")


def main() -> None:
    args = parse_args()
    repo = Path(__file__).resolve().parents[1]
    source_dir = Path(args.source).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    copy_metadata(repo, source_dir, output_dir)

    components = []
    for component, filename in COMPONENTS.items():
        components.append(convert_component(source_dir, output_dir, component, filename, args.precision))

    manifest = {
        "format": "soulx-singer-mlx",
        "source": "Soul-AILab/SoulX-Singer",
        "official_code": "https://github.com/Soul-AILab/SoulX-Singer",
        "precision": args.precision,
        "dtype": "float32" if args.precision == "fp32" else "bfloat16",
        "components": components,
        "runtime": {
            "svs": "SoulXSinger checkpoint, saved as MLX-compatible safetensors",
            "svc": "SoulXSingerSVC checkpoint, saved as MLX-compatible safetensors",
            "decoder": "full audio generation currently uses the official PyTorch bridge",
        },
    }
    (output_dir / "mlx_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "config.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {output_dir}")


if __name__ == "__main__":
    main()
