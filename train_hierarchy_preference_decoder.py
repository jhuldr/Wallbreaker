#!/usr/bin/env python

import argparse
import subprocess
import sys
from pathlib import Path


WALLBREAKER_ROOT = Path(__file__).resolve().parent
LOCAL_SRC = WALLBREAKER_ROOT / "src"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a clean teacher, fit a hierarchy-preference estimator, then train a decoded student."
    )
    parser.add_argument("--teacher_name", type=str, required=True)
    parser.add_argument("--preference_name", type=str, required=True)
    parser.add_argument("--student_name", type=str, required=True)
    parser.add_argument(
        "--reuse_preference_checkpoint",
        type=str,
        default=None,
        help="Optional existing hierarchy-preference checkpoint to reuse instead of retraining.",
    )
    parser.add_argument("--subj", type=int, default=1)
    parser.add_argument("--num_sessions", type=float, default=40)
    parser.add_argument("--data_path", type=str, default="data/mindeyev2")
    parser.add_argument("--imagery_data_path", type=str, default="data/umn-imagery")
    parser.add_argument("--cache_dir", type=str, default="cache")
    parser.add_argument("--nsd_root", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight_decay", type=float, default=100000)
    parser.add_argument("--ridge_chunk_size", type=int, default=256)
    parser.add_argument("--ridge_backend", type=str, default="torch", choices=["sklearn", "torch"])
    parser.add_argument("--ridge_torch_dtype", type=str, default="float32", choices=["float32", "float64"])
    parser.add_argument("--caption_type", type=str, default="medium", choices=["coco", "short", "medium", "schmedium"])
    parser.add_argument("--roi_strategy", type=str, default="all")
    parser.add_argument("--roi_projection", type=str, default="none")
    parser.add_argument("--roi_gate_early", type=float, default=1.0)
    parser.add_argument("--roi_gate_mid", type=float, default=1.0)
    parser.add_argument("--roi_gate_high", type=float, default=1.0)
    parser.add_argument("--roi_gate_other", type=float, default=1.0)
    parser.add_argument("--teacher_targets", nargs="+", default=["text", "image", "blurry"])
    parser.add_argument("--importance_drop_scale", type=float, default=0.0)
    parser.add_argument("--teacher_gate_mode", type=str, default="sensitivity", choices=["sensitivity", "gt_delta", "mixed"])
    parser.add_argument("--teacher_sensitivity_weight", type=float, default=1.0)
    parser.add_argument("--teacher_gt_delta_weight", type=float, default=0.0)
    parser.add_argument("--predictor_alpha", type=float, default=1.0)
    parser.add_argument("--gate_temperature", type=float, default=0.7)
    parser.add_argument("--gate_sharpen_power", type=float, default=2.0)
    parser.add_argument("--gate_apply_scale", type=float, default=3.0)
    parser.add_argument("--hierarchical_dropout", type=str, default="biased_hierarchical")
    parser.add_argument("--biased_dropout_profiles", nargs="+", default=["0.0,1.0,1.0", "1.0,0.0,1.0", "1.0,1.0,0.0"])
    parser.add_argument("--biased_dropout_profile_probs", nargs="+", type=float, default=[0.34, 0.33, 0.33])
    parser.add_argument("--preserve_clean_vision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--roi_subspace_augment_prob", type=float, default=1.0)
    parser.add_argument("--roi_subspace_rank", type=int, default=8)
    parser.add_argument("--roi_rotation_strength", type=float, default=0.35)
    parser.add_argument("--roi_mix_strength", type=float, default=0.20)
    parser.add_argument("--roi_bottleneck_augment_prob", type=float, default=0.0)
    parser.add_argument("--roi_bottleneck_rank", type=int, default=16)
    parser.add_argument("--roi_bottleneck_early_keep_ratio", type=float, default=0.25)
    parser.add_argument("--roi_bottleneck_mid_keep_ratio", type=float, default=0.50)
    parser.add_argument("--roi_bottleneck_high_keep_ratio", type=float, default=0.85)
    parser.add_argument("--roi_bottleneck_residual_scale", type=float, default=0.15)
    parser.add_argument("--roi_bottleneck_mix_strength", type=float, default=0.15)
    parser.add_argument("--roi_bottleneck_noise_std", type=float, default=0.0)
    parser.add_argument("--force", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def maybe_add(cmd, flag, value):
    if value is None:
        return
    cmd.extend([flag, str(value)])


def run_cmd(cmd):
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    args = parse_args()
    py = sys.executable

    teacher_cmd = [
        py,
        str(LOCAL_SRC / "pipeline_hierarchy.py"),
        "--run", "train",
        "--model_name", args.teacher_name,
        "--checkpoint_name", args.teacher_name,
        "--subj", str(args.subj),
        "--num_sessions", str(args.num_sessions),
        "--mode", "vision",
        "--encoder_type", "ridge",
        "--ridge_backend", args.ridge_backend,
        "--ridge_torch_dtype", args.ridge_torch_dtype,
        "--weight_decay", str(args.weight_decay),
        "--ridge_chunk_size", str(args.ridge_chunk_size),
        "--caption_type", args.caption_type,
        "--roi_strategy", args.roi_strategy,
        "--roi_projection", args.roi_projection,
        "--roi_gate_early", str(args.roi_gate_early),
        "--roi_gate_mid", str(args.roi_gate_mid),
        "--roi_gate_high", str(args.roi_gate_high),
        "--roi_gate_other", str(args.roi_gate_other),
        "--hierarchical_dropout", "none",
        "--train_targets", "image", "text", "blurry", "prompt", "retrieval",
        "--dual_guidance",
        "--blurry_recon",
        "--prompt_recon",
        "--retrieval",
        "--data_path", args.data_path,
        "--imagery_data_path", args.imagery_data_path,
        "--cache_dir", args.cache_dir,
    ]
    maybe_add(teacher_cmd, "--nsd_root", args.nsd_root)
    if args.force:
        teacher_cmd.append("--force")
    run_cmd(teacher_cmd)

    preference_checkpoint_name = args.reuse_preference_checkpoint or args.preference_name
    if args.reuse_preference_checkpoint is None:
        preference_cmd = [
            py,
            str(LOCAL_SRC / "train_hierarchy_preference_model.py"),
            "--base_checkpoint", args.teacher_name,
            "--save_name", args.preference_name,
            "--subj", str(args.subj),
            "--num_sessions", str(args.num_sessions),
            "--data_path", args.data_path,
            "--imagery_data_path", args.imagery_data_path,
            "--cache_dir", args.cache_dir,
            "--seed", str(args.seed),
            "--weight_decay", str(args.weight_decay),
            "--ridge_chunk_size", str(args.ridge_chunk_size),
            "--ridge_torch_dtype", args.ridge_torch_dtype,
            "--caption_type", args.caption_type,
            "--roi_strategy", args.roi_strategy,
            "--roi_gate_early", str(args.roi_gate_early),
            "--roi_gate_mid", str(args.roi_gate_mid),
            "--roi_gate_high", str(args.roi_gate_high),
            "--roi_gate_other", str(args.roi_gate_other),
            "--importance_drop_scale", str(args.importance_drop_scale),
            "--teacher_gate_mode", args.teacher_gate_mode,
            "--teacher_sensitivity_weight", str(args.teacher_sensitivity_weight),
            "--teacher_gt_delta_weight", str(args.teacher_gt_delta_weight),
            "--predictor_alpha", str(args.predictor_alpha),
            "--gate_temperature", str(args.gate_temperature),
            "--gate_sharpen_power", str(args.gate_sharpen_power),
            "--gate_apply_scale", str(args.gate_apply_scale),
            "--teacher_targets", *args.teacher_targets,
        ]
        maybe_add(preference_cmd, "--nsd_root", args.nsd_root)
        run_cmd(preference_cmd)
    else:
        print(f"Reusing existing hierarchy-preference checkpoint: {preference_checkpoint_name}")

    student_cmd = [
        py,
        str(LOCAL_SRC / "pipeline_hierarchy.py"),
        "--run", "train",
        "--model_name", args.student_name,
        "--checkpoint_name", args.student_name,
        "--subj", str(args.subj),
        "--num_sessions", str(args.num_sessions),
        "--mode", "vision",
        "--encoder_type", "ridge",
        "--ridge_backend", args.ridge_backend,
        "--ridge_torch_dtype", args.ridge_torch_dtype,
        "--weight_decay", str(args.weight_decay),
        "--ridge_chunk_size", str(args.ridge_chunk_size),
        "--caption_type", args.caption_type,
        "--roi_strategy", args.roi_strategy,
        "--roi_projection", args.roi_projection,
        "--roi_gate_early", str(args.roi_gate_early),
        "--roi_gate_mid", str(args.roi_gate_mid),
        "--roi_gate_high", str(args.roi_gate_high),
        "--roi_gate_other", str(args.roi_gate_other),
        "--hierarchical_dropout", args.hierarchical_dropout,
        "--preserve_clean_vision" if args.preserve_clean_vision else "--no-preserve_clean_vision",
        "--roi_subspace_augment_prob", str(args.roi_subspace_augment_prob),
        "--roi_subspace_rank", str(args.roi_subspace_rank),
        "--roi_rotation_strength", str(args.roi_rotation_strength),
        "--roi_mix_strength", str(args.roi_mix_strength),
        "--roi_bottleneck_augment_prob", str(args.roi_bottleneck_augment_prob),
        "--roi_bottleneck_rank", str(args.roi_bottleneck_rank),
        "--roi_bottleneck_early_keep_ratio", str(args.roi_bottleneck_early_keep_ratio),
        "--roi_bottleneck_mid_keep_ratio", str(args.roi_bottleneck_mid_keep_ratio),
        "--roi_bottleneck_high_keep_ratio", str(args.roi_bottleneck_high_keep_ratio),
        "--roi_bottleneck_residual_scale", str(args.roi_bottleneck_residual_scale),
        "--roi_bottleneck_mix_strength", str(args.roi_bottleneck_mix_strength),
        "--roi_bottleneck_noise_std", str(args.roi_bottleneck_noise_std),
        "--train_targets", "image", "text", "blurry", "prompt", "retrieval",
        "--dual_guidance",
        "--blurry_recon",
        "--prompt_recon",
        "--retrieval",
        "--learned_roi_gate",
        "--learned_roi_gate_checkpoint", preference_checkpoint_name,
        "--data_path", args.data_path,
        "--imagery_data_path", args.imagery_data_path,
        "--cache_dir", args.cache_dir,
    ]
    if args.biased_dropout_profiles:
        student_cmd.extend(["--biased_dropout_profiles", *args.biased_dropout_profiles])
    if args.biased_dropout_profile_probs:
        student_cmd.extend(["--biased_dropout_profile_probs", *[str(v) for v in args.biased_dropout_profile_probs]])
    maybe_add(student_cmd, "--nsd_root", args.nsd_root)
    if args.force:
        student_cmd.append("--force")
    run_cmd(student_cmd)


if __name__ == "__main__":
    main()
