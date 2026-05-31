#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize SoulX-Singer MLX safetensors checkpoints.")
    parser.add_argument("--source", required=True, help="Source bf16/fp32 converted directory.")
    parser.add_argument("--output", required=True, help="Output quantized directory.")
    parser.add_argument("--bits", type=int, choices=[4, 8], required=True)
    parser.add_argument("--group-size", type=int, default=64)
    return parser.parse_args()


def component_weight_files(component_dir: Path) -> list[Path]:
    source = component_dir / "model.safetensors"
    if source.exists():
        return [source]
    index = component_dir / "model.safetensors.index.json"
    if index.exists():
        data = json.loads(index.read_text(encoding="utf-8"))
        return [component_dir / name for name in sorted(set(data["weight_map"].values()))]
    shards = sorted(component_dir.glob("model-*-of-*.safetensors"))
    if shards:
        return shards
    raise FileNotFoundError(f"no weights found under {component_dir}")


def copy_metadata(source: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if item.name in {"svs", "svc"}:
            continue
        dst = output / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)
    manifest_path = output / "mlx_manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def quantize_array(name: str, array: mx.array, bits: int, group_size: int) -> dict[str, mx.array]:
    if array.dtype not in (mx.float16, mx.float32, mx.bfloat16):
        return {name: array}
    if array.ndim < 2 or array.shape[-1] % group_size != 0:
        return {name: array.astype(mx.bfloat16)}
    qweight, scales, biases = mx.quantize(array, group_size=group_size, bits=bits, mode="affine")
    mx.eval(qweight, scales, biases)
    return {
        f"{name}.qweight": qweight,
        f"{name}.scales": scales,
        f"{name}.biases": biases,
    }


def quantize_component(source_dir: Path, output_dir: Path, component: str, bits: int, group_size: int) -> dict:
    component_out = output_dir / component
    component_out.mkdir(parents=True, exist_ok=True)
    arrays_out: dict[str, mx.array] = {}
    quantized = 0
    kept = 0
    for file in component_weight_files(source_dir / component):
        arrays = mx.load(str(file))
        for name, array in arrays.items():
            converted = quantize_array(name, array, bits=bits, group_size=group_size)
            if len(converted) == 3 and f"{name}.qweight" in converted:
                quantized += 1
            else:
                kept += 1
            arrays_out.update(converted)
    mx.save_safetensors(str(component_out / "model.safetensors"), arrays_out)
    return {
        "component": component,
        "quantized_tensors": quantized,
        "kept_tensors": kept,
    }


def main() -> None:
    args = parse_args()
    source = Path(args.source).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    manifest = copy_metadata(source, output)
    results = []
    for component in ["svs", "svc"]:
        if (source / component).exists():
            results.append(quantize_component(source, output, component, args.bits, args.group_size))
    manifest["precision"] = f"{args.bits}bit"
    manifest["quantization"] = {
        "bits": args.bits,
        "group_size": args.group_size,
        "mode": "affine",
        "layout": "each quantized tensor is stored as .qweight/.scales/.biases",
    }
    manifest["quantization_summary"] = results
    (output / "mlx_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "config.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
