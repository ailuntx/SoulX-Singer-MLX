#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


SIZE_RE = re.compile(r"^(\d+(?:\.\d+)?)([KMG]i?B?|B)?$", re.IGNORECASE)


def parse_size(value: str) -> int:
    match = SIZE_RE.match(value.strip())
    if not match:
        raise argparse.ArgumentTypeError(f"invalid size: {value}")
    number = float(match.group(1))
    unit = (match.group(2) or "B").lower()
    multipliers = {
        "b": 1,
        "kb": 1000,
        "kib": 1024,
        "mb": 1000**2,
        "mib": 1024**2,
        "gb": 1000**3,
        "gib": 1024**3,
    }
    return int(number * multipliers[unit])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Shard nested SoulX-Singer safetensors component directories.")
    parser.add_argument("model_dir", help="Directory containing svs/ and svc/ subdirectories.")
    parser.add_argument("--max-shard-size", type=parse_size, default=parse_size("128MiB"))
    parser.add_argument("--remove-source", action="store_true")
    return parser.parse_args()


def tensor_nbytes(tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def shard_component(component_dir: Path, max_shard_size: int, remove_source: bool) -> list[str]:
    source = component_dir / "model.safetensors"
    if not source.exists():
        shards = sorted(component_dir.glob("model-*-of-*.safetensors"))
        return [p.name for p in shards]

    tmp = component_dir / ".shard_tmp"
    tmp.mkdir(exist_ok=True)
    for old in tmp.glob("*.safetensors"):
        old.unlink()

    index: dict[str, str] = {}
    total_size = 0
    pending = {}
    pending_size = 0
    shard_paths: list[Path] = []
    shard_id = 1

    def flush() -> None:
        nonlocal pending, pending_size, shard_id
        if not pending:
            return
        path = tmp / f"model-{shard_id:05d}.safetensors"
        save_file(pending, path)
        for key in pending:
            index[key] = path.name
        shard_paths.append(path)
        pending = {}
        pending_size = 0
        shard_id += 1

    with safe_open(source, framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            size = tensor_nbytes(tensor)
            total_size += size
            if pending and pending_size + size > max_shard_size:
                flush()
            pending[key] = tensor
            pending_size += size
    flush()

    total_shards = len(shard_paths)
    width = max(5, int(math.log10(total_shards)) + 1)
    final_names = []
    for i, path in enumerate(shard_paths, start=1):
        final_name = f"model-{i:0{width}d}-of-{total_shards:0{width}d}.safetensors"
        final_path = component_dir / final_name
        if final_path.exists():
            final_path.unlink()
        path.replace(final_path)
        final_names.append(final_name)
        for key, name in list(index.items()):
            if name == path.name:
                index[key] = final_name

    tmp.rmdir()
    (component_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": index}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if remove_source:
        source.unlink()
    return final_names


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir).expanduser().resolve()
    manifest_path = model_dir / "mlx_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for component in ["svs", "svc"]:
        component_dir = model_dir / component
        if not component_dir.exists():
            continue
        names = shard_component(component_dir, args.max_shard_size, args.remove_source)
        for comp in manifest.get("components", []):
            if comp.get("component") == component:
                comp["weight_files"] = names
    if manifest:
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (model_dir / "config.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"sharded {model_dir}")


if __name__ == "__main__":
    main()
