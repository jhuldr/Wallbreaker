#!/usr/bin/env python

import argparse
import copy
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

SRC_ROOT = Path(__file__).resolve().parent
WALLBREAKER_ROOT = SRC_ROOT.parent.parent
os.chdir(SRC_ROOT)
sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(SRC_ROOT / "StableCascade"))

import pipeline as base
import pipeline_hierarchy as roi


def parse_args():
    parser = argparse.ArgumentParser(description="Train a teacher-supervised ROI gate predictor.")
    parser.add_argument("--base_checkpoint", type=str, required=True, help="Frozen teacher checkpoint name under train_logs.")
    parser.add_argument("--save_name", type=str, required=True, help="Checkpoint folder that will store roi_gate_state.pkl.")
    parser.add_argument("--subj", type=int, default=1)
    parser.add_argument("--num_sessions", type=float, default=40)
    parser.add_argument("--data_path", type=str, default="data/mindeyev2")
    parser.add_argument("--imagery_data_path", type=str, default="data/umn-imagery")
    parser.add_argument("--cache_dir", type=str, default="cache")
    parser.add_argument("--nsd_root", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight_decay", type=float, default=100000)
    parser.add_argument("--ridge_chunk_size", type=int, default=256)
    parser.add_argument("--ridge_torch_dtype", type=str, default="float32", choices=["float32", "float64"])
    parser.add_argument("--caption_type", type=str, default="medium", choices=["coco", "short", "medium", "schmedium"])
    parser.add_argument("--roi_strategy", type=str, default="all", choices=roi.ROI_STRATEGY_CHOICES)
    parser.add_argument("--roi_gate_early", type=float, default=1.0)
    parser.add_argument("--roi_gate_mid", type=float, default=1.0)
    parser.add_argument("--roi_gate_high", type=float, default=1.0)
    parser.add_argument("--roi_gate_other", type=float, default=1.0)
    parser.add_argument("--teacher_targets", nargs="+", default=["text", "image", "blurry"], choices=["text", "image", "blurry"])
    parser.add_argument("--importance_drop_scale", type=float, default=0.0)
    parser.add_argument("--teacher_gate_mode", type=str, default="gt_delta", choices=["sensitivity", "gt_delta", "mixed"])
    parser.add_argument("--teacher_sensitivity_weight", type=float, default=0.0)
    parser.add_argument("--teacher_gt_delta_weight", type=float, default=1.0)
    parser.add_argument("--predictor_alpha", type=float, default=1.0)
    parser.add_argument("--gate_temperature", type=float, default=0.7)
    parser.add_argument("--gate_sharpen_power", type=float, default=2.0)
    parser.add_argument("--gate_apply_scale", type=float, default=3.0)
    return parser.parse_args()


def build_base_args(args, checkpoint_name):
    cfg = copy.deepcopy(args)
    cfg.model_name = checkpoint_name
    cfg.checkpoint_name = checkpoint_name
    cfg.mode = "vision"
    cfg.embedding_data_path = args.imagery_data_path
    cfg.raw_path = str(WALLBREAKER_ROOT / "raw_outputs")
    cfg.criteria = "all"
    cfg.force = False
    cfg.compile_models = False
    cfg.save_raw = False
    cfg.filter_contrast = True
    cfg.filter_sharpness = True
    cfg.normalize_preds = True
    cfg.dual_guidance = True
    cfg.prompt_recon = True
    cfg.blurry_recon = True
    cfg.retrieval = True
    cfg.encoder_type = "ridge"
    cfg.ridge_backend = "torch"
    cfg.weight_decay = args.weight_decay
    cfg.ridge_chunk_size = args.ridge_chunk_size
    cfg.ridge_torch_dtype = args.ridge_torch_dtype
    cfg.train_targets = ["image", "text", "blurry"]
    cfg.semantic_first_target = "none"
    cfg.semantic_first_downstream_targets = ["image", "blurry"]
    cfg.semantic_first_reduce = "mean"
    cfg.topdown_residual_source_strategy = "none"
    cfg.topdown_residual_downstream_targets = ["image", "blurry"]
    cfg.topdown_residual_semantic_target = "text"
    cfg.topdown_residual_semantic_reduce = "mean"
    cfg.late_fusion_source_strategy = "none"
    cfg.late_fusion_downstream_targets = ["image"]
    cfg.late_fusion_semantic_target = "text"
    cfg.late_fusion_reduce = "mean"
    cfg.late_fusion_alpha = 0.8
    cfg.late_fusion_beta = 0.2
    cfg.bipath_hierarchical = False
    cfg.iterrefine_text_image = False
    cfg.use_dual_path_conditioner = False
    cfg.dual_path_checkpoint = None
    cfg.use_block_dual_path_adapter = False
    cfg.block_dual_path_checkpoint = None
    cfg.gap_soft_targets = False
    cfg.roi_profile_target_shaping = False
    cfg.hier_uncertainty_prior = False
    return base.resolve_paths(cfg)


def flatten_pred(pred):
    if isinstance(pred, torch.Tensor):
        return pred.to(torch.float32).reshape(len(pred), -1).cpu()
    return torch.as_tensor(pred, dtype=torch.float32).reshape(len(pred), -1)


def cosine_distance(clean_pred, drop_pred):
    clean_flat = flatten_pred(clean_pred)
    drop_flat = flatten_pred(drop_pred)
    return (1.0 - torch.nn.functional.cosine_similarity(clean_flat, drop_flat, dim=1)).cpu().numpy()


def gt_error_delta(target_name, clean_pred, drop_pred, targets):
    gt = flatten_pred(targets[target_name]["tensor"])
    clean_flat = flatten_pred(clean_pred)
    drop_flat = flatten_pred(drop_pred)
    if target_name == "blurry":
        clean_err = torch.mean((clean_flat - gt) ** 2, dim=1)
        drop_err = torch.mean((drop_flat - gt) ** 2, dim=1)
    else:
        clean_err = 1.0 - torch.nn.functional.cosine_similarity(clean_flat, gt, dim=1)
        drop_err = 1.0 - torch.nn.functional.cosine_similarity(drop_flat, gt, dim=1)
    return (drop_err - clean_err).cpu().numpy()


def apply_group_drop(x, dropout_masks, group_name, scale):
    x_drop = np.asarray(x, dtype=np.float32).copy()
    cols = np.asarray(dropout_masks[group_name], dtype=bool)
    if cols.any():
        x_drop[:, cols] *= float(scale)
    return x_drop


def fit_ridge_multioutput(x, y, alpha):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_mean = x.mean(axis=0, keepdims=True)
    x_std = x.std(axis=0, keepdims=True)
    x_std = np.where(x_std < 1e-6, 1.0, x_std)
    x_norm = (x - x_mean) / x_std
    y_mean = y.mean(axis=0, keepdims=True)
    y_centered = y - y_mean
    eye = np.eye(x_norm.shape[1], dtype=np.float64)
    coef = np.linalg.solve(x_norm.T @ x_norm + alpha * eye, x_norm.T @ y_centered)
    intercept = y_mean.squeeze(0)
    return {
        "coef": coef.astype(np.float32),
        "intercept": intercept.astype(np.float32),
        "feature_mean": x_mean.squeeze(0).astype(np.float32),
        "feature_std": x_std.squeeze(0).astype(np.float32),
    }


def predict_ridge_multioutput(state, x):
    x = np.asarray(x, dtype=np.float32)
    x_norm = (x - state["feature_mean"]) / state["feature_std"]
    return x_norm @ state["coef"] + state["intercept"]


def sharpen_simplex_weights(weights, temperature, power):
    w = np.asarray(weights, dtype=np.float32)
    w = np.clip(w, 1e-6, None)
    logits = np.log(w)
    scaled = logits / max(float(temperature), 1e-6)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs = probs / probs.sum(axis=1, keepdims=True)
    if power != 1.0:
        probs = np.power(np.clip(probs, 1e-6, 1.0), float(power))
        probs = probs / probs.sum(axis=1, keepdims=True)
    return probs.astype(np.float32, copy=False)


def main():
    args = parse_args()
    device = base.get_device()
    base.utils.seed_everything(args.seed)

    teacher_args = build_base_args(args, args.base_checkpoint)
    save_args = build_base_args(args, args.save_name)
    save_args.checkpoint_name = args.save_name
    save_args.model_name = args.save_name
    save_args.train_log_dir = Path(save_args.train_log_dir.parent) / args.save_name
    save_args.train_log_dir.mkdir(parents=True, exist_ok=True)

    x_raw, _targets = base.build_train_targets(teacher_args, device)
    x_raw = np.asarray(x_raw, dtype=np.float32).reshape(len(x_raw), -1)
    roi_masks = roi.load_subject_roi_masks(args)
    if x_raw.shape[1] != roi_masks["counts"]["all"]:
        raise ValueError(
            f"ROI mask dimension mismatch: betas have {x_raw.shape[1]} voxels but nsdgeneral ROI has {roi_masks['counts']['all']}"
        )

    x_proc, dropout_masks = roi.apply_roi_strategy(x_raw, roi_masks, args.roi_strategy)
    x_proc = roi.apply_roi_gating(x_proc, dropout_masks, args)
    features = roi.compute_roi_gate_features(x_proc, dropout_masks)
    print(f"Prepared ROI gate features: x={x_proc.shape}, features={features.shape}")

    clean_preds = {}
    for target_name in args.teacher_targets:
        pred = base.predict_target_from_voxels(teacher_args, target_name, x_proc, device)
        pred = base.maybe_apply_target_normalization(teacher_args, target_name, pred)
        clean_preds[target_name] = pred

    importance_terms = {}
    for group_name in ("early", "mid", "high"):
        x_drop = apply_group_drop(x_proc, dropout_masks, group_name, args.importance_drop_scale)
        target_scores = []
        for target_name in args.teacher_targets:
            pred_drop = base.predict_target_from_voxels(teacher_args, target_name, x_drop, device)
            pred_drop = base.maybe_apply_target_normalization(teacher_args, target_name, pred_drop)
            diff = cosine_distance(clean_preds[target_name], pred_drop)
            diff = diff / max(float(np.mean(diff)), 1e-6)
            delta = gt_error_delta(target_name, clean_preds[target_name], pred_drop, _targets)
            delta = np.clip(delta, a_min=0.0, a_max=None)
            delta_mean = float(np.mean(delta))
            if delta_mean > 0:
                delta = delta / max(delta_mean, 1e-6)
            if args.teacher_gate_mode == "sensitivity":
                score = diff
            elif args.teacher_gate_mode == "gt_delta":
                score = delta
            else:
                score = (
                    float(args.teacher_sensitivity_weight) * diff
                    + float(args.teacher_gt_delta_weight) * delta
                )
            target_scores.append(score)
        importance_terms[group_name] = np.mean(np.stack(target_scores, axis=1), axis=1)
        print(
            f"Teacher importance [{group_name}] "
            f"mean={importance_terms[group_name].mean():.4f} std={importance_terms[group_name].std():.4f}"
        )

    raw_importance = np.stack(
        [importance_terms["early"], importance_terms["mid"], importance_terms["high"]],
        axis=1,
    ).astype(np.float32, copy=False)
    raw_importance = np.clip(raw_importance, a_min=1e-6, a_max=None)
    importance = raw_importance / raw_importance.sum(axis=1, keepdims=True)
    gate_targets = sharpen_simplex_weights(
        importance,
        temperature=args.gate_temperature,
        power=args.gate_sharpen_power,
    )

    predictor_state = fit_ridge_multioutput(features, gate_targets, alpha=float(args.predictor_alpha))
    train_pred = np.clip(predict_ridge_multioutput(predictor_state, features), 1e-6, None).astype(np.float32, copy=False)
    train_pred = train_pred / train_pred.sum(axis=1, keepdims=True)
    mae = np.mean(np.abs(train_pred - gate_targets), axis=0)

    state = {
        **predictor_state,
        "gate_format": "simplex",
        "gate_apply_scale": float(args.gate_apply_scale),
        "gate_temperature": float(args.gate_temperature),
        "gate_sharpen_power": float(args.gate_sharpen_power),
        "feature_names": [
            "early_mean_abs", "early_std", "early_rms",
            "mid_mean_abs", "mid_std", "mid_rms",
            "high_mean_abs", "high_std", "high_rms",
        ],
        "teacher_targets": list(args.teacher_targets),
        "importance_drop_scale": float(args.importance_drop_scale),
        "predictor_alpha": float(args.predictor_alpha),
        "train_mae": mae.astype(np.float32),
    }

    with open(save_args.train_log_dir / "roi_gate_state.pkl", "wb") as f:
        pickle.dump(state, f)

    np.save(save_args.train_log_dir / "roi_gate_targets.npy", gate_targets)
    np.save(save_args.train_log_dir / "roi_gate_train_pred.npy", train_pred)
    np.save(save_args.train_log_dir / "roi_gate_importance.npy", importance)

    summary = (
        f"Saved ROI gate predictor to {save_args.train_log_dir / 'roi_gate_state.pkl'}\n"
        f"teacher_targets={','.join(args.teacher_targets)}\n"
        f"importance_drop_scale={args.importance_drop_scale}\n"
        f"teacher_gate_mode={args.teacher_gate_mode}\n"
        f"teacher_sensitivity_weight={args.teacher_sensitivity_weight}\n"
        f"teacher_gt_delta_weight={args.teacher_gt_delta_weight}\n"
        f"predictor_alpha={args.predictor_alpha}\n"
        f"gate_temperature={args.gate_temperature}\n"
        f"gate_sharpen_power={args.gate_sharpen_power}\n"
        f"gate_apply_scale={args.gate_apply_scale}\n"
        f"gate_target_mean early={gate_targets[:,0].mean():.4f} mid={gate_targets[:,1].mean():.4f} high={gate_targets[:,2].mean():.4f}\n"
        f"train_pred_mean early={train_pred[:,0].mean():.4f} mid={train_pred[:,1].mean():.4f} high={train_pred[:,2].mean():.4f}\n"
        f"train_mae early={mae[0]:.4f} mid={mae[1]:.4f} high={mae[2]:.4f}\n"
    )
    (save_args.train_log_dir / "roi_gate_summary.txt").write_text(summary)
    print(summary.strip())


if __name__ == "__main__":
    main()
