#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cli.inference import process as process_svs
from cli.inference_svc import process as process_svc
from scripts.mlx_bridge import load_component_state
from soulxsinger.models.soulxsinger import SoulXSinger
from soulxsinger.models.soulxsinger_svc import SoulXSingerSVC
from soulxsinger.utils.file_utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SoulX-Singer from MLX safetensors through the official PyTorch bridge.")
    parser.add_argument("--model", required=True, help="SoulX-Singer MLX checkpoint directory.")
    parser.add_argument("--component", choices=["svs", "svc"], default="svs")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--config", default="soulxsinger/config/soulxsinger.yaml")
    parser.add_argument("--save_dir", default="outputs_mlx_bridge")
    parser.add_argument("--prompt_wav_path", default="example/audio/zh_prompt.mp3")
    parser.add_argument("--prompt_metadata_path", default="example/audio/zh_prompt.json")
    parser.add_argument("--target_metadata_path", default="example/audio/zh_target.json")
    parser.add_argument("--target_wav_path", default="example/audio/music.mp3")
    parser.add_argument("--prompt_f0_path", default="example/audio/zh_prompt_f0.npy")
    parser.add_argument("--target_f0_path", default="example/audio/music_f0.npy")
    parser.add_argument("--phoneset_path", default="soulxsinger/utils/phoneme/phone_set.json")
    parser.add_argument("--control", choices=["melody", "score"], default="melody")
    parser.add_argument("--auto_shift", action="store_true")
    parser.add_argument("--pitch_shift", type=int, default=0)
    parser.add_argument("--n_steps", type=int, default=None)
    parser.add_argument("--cfg", type=float, default=None)
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.n_steps is not None:
        config.infer.n_steps = args.n_steps
    if args.cfg is not None:
        config.infer.cfg = args.cfg
    args.use_fp16 = args.fp16

    if args.component == "svs":
        model = SoulXSinger(config).to(args.device)
        state = load_component_state(args.model, "svs")
        model.load_state_dict(state, strict=True)
        model.eval().to(args.device)
        process_svs(args, config, model)
    else:
        model = SoulXSingerSVC(config).to(args.device)
        state = load_component_state(args.model, "svc")
        model.load_state_dict(state, strict=True)
        model.eval().to(args.device)
        process_svc(args, config, model)


if __name__ == "__main__":
    main()
