#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from safetensors import safe_open


def weight_files(component_dir: Path) -> list[Path]:
    single = component_dir / "model.safetensors"
    if single.exists():
        return [single]
    index = component_dir / "model.safetensors.index.json"
    if index.exists():
        data = json.loads(index.read_text(encoding="utf-8"))
        return [component_dir / name for name in sorted(set(data["weight_map"].values()))]
    shards = sorted(component_dir.glob("model-*-of-*.safetensors"))
    if shards:
        return shards
    raise FileNotFoundError(f"no safetensors weights found under {component_dir}")


def _mx_to_torch(array: mx.array) -> torch.Tensor:
    if array.dtype in (mx.float16, mx.float32, mx.bfloat16):
        array = array.astype(mx.float32)
    return torch.from_numpy(np.array(array)).contiguous()


def load_component_state(model_dir: str | Path, component: str) -> dict[str, torch.Tensor]:
    model_dir = Path(model_dir).expanduser().resolve()
    component_dir = model_dir / component
    manifest = json.loads((model_dir / "mlx_manifest.json").read_text(encoding="utf-8"))
    quant = manifest.get("quantization")
    if not quant:
        state = {}
        for file in weight_files(component_dir):
            with safe_open(file, framework="pt", device="cpu") as f:
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    if tensor.is_floating_point():
                        tensor = tensor.float()
                    state[key] = tensor.contiguous()
        return state

    bits = int(quant["bits"])
    group_size = int(quant.get("group_size", 64))
    raw = {}
    for file in weight_files(component_dir):
        raw.update(mx.load(str(file)))

    state: dict[str, torch.Tensor] = {}
    qweights = {}
    scales = {}
    biases = {}
    for key, array in raw.items():
        if key.endswith(".qweight"):
            qweights[key.removesuffix(".qweight")] = array
        elif key.endswith(".scales"):
            scales[key.removesuffix(".scales")] = array
        elif key.endswith(".biases"):
            biases[key.removesuffix(".biases")] = array
        else:
            state[key] = _mx_to_torch(array)

    for key, qweight in qweights.items():
        dequant = mx.dequantize(
            qweight,
            scales[key],
            biases[key],
            group_size=group_size,
            bits=bits,
            mode="affine",
            dtype=mx.bfloat16,
        )
        mx.eval(dequant)
        state[key] = _mx_to_torch(dequant)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect/load SoulX-Singer MLX safetensors components.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--component", choices=["svs", "svc"], required=True)
    args = parser.parse_args()
    state = load_component_state(args.model, args.component)
    total = sum(t.numel() for t in state.values())
    print(f"loaded {len(state)} tensors from {args.model}/{args.component}; numel={total}")


if __name__ == "__main__":
    main()
