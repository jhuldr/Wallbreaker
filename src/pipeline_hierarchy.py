#!/usr/bin/env python
# coding: utf-8

import argparse
import os
import pickle
import sys
from pathlib import Path

import nibabel as nb
import numpy as np
import torch
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA

SRC_ROOT = Path(__file__).resolve().parent
WALLBREAKER_ROOT = SRC_ROOT.parent.parent
os.chdir(SRC_ROOT)
sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(SRC_ROOT / "StableCascade"))

import pipeline as base
import utils


ROI_STRATEGY_CHOICES = [
    "all",
    "only_early",
    "only_mid",
    "only_high",
    "only_mid_high",
    "only_non_early",
]
ROI_PROJECTION_CHOICES = ["none", "pca", "pls"]
HIERARCHICAL_DROPOUT_CHOICES = [
    "none",
    "early_non_early",
    "early_mid_high",
    "five_pattern",
    "roi_attenuation",
    "biased_hierarchical",
]
_ROI_MASK_CACHE = {}
ORIGINAL_BUILD_TRAIN_TARGETS = base.build_train_targets
ORIGINAL_LOAD_INFERENCE_INPUTS = base.load_inference_inputs


def parse_args():
    parser = argparse.ArgumentParser(description="ROI-aware Wallbreaker train / test / eval pipeline")
    parser.add_argument(
        "--run",
        nargs="+",
        default=["all"],
        choices=["train", "test", "eval", "all"],
        help="Which stages to run.",
    )
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--checkpoint_name", type=str, default=None)
    parser.add_argument("--data_path", type=str, default="data/mindeyev2")
    parser.add_argument("--imagery_data_path", type=str, default=None)
    parser.add_argument("--embedding_data_path", type=str, default=None)
    parser.add_argument("--cache_dir", type=str, default="cache")
    parser.add_argument("--subj", type=int, default=1, choices=[1, 2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--num_sessions", type=float, default=40)
    parser.add_argument("--mode", type=str, default="vision", choices=["vision", "imagery", "shared1000", "synthetic"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--weight_decay", type=float, default=100000)
    parser.add_argument("--max_iter", type=int, default=50000)
    parser.add_argument("--ridge_chunk_size", type=int, default=256)
    parser.add_argument("--ridge_backend", type=str, default="sklearn", choices=["sklearn", "torch"])
    parser.add_argument("--ridge_torch_dtype", type=str, default="float32", choices=["float32", "float64"])
    parser.add_argument(
        "--ridge_consistency_lambda",
        type=float,
        default=0.0,
        help=(
            "Optional consistency regularization strength for torch ridge. "
            "When > 0, paired original/augmented rows are encouraged to have similar predictions."
        ),
    )
    parser.add_argument("--encoder_type", type=str, default="ridge", choices=["ridge", "rrr", "mlp", "roi_gnn", "roi_joint_mlp"])
    parser.add_argument("--rrr_rank", type=int, default=256, help="Target latent rank for reduced-rank regression.")
    parser.add_argument(
        "--rrr_fit_max_samples",
        type=int,
        default=12000,
        help="Maximum number of training rows used to fit the output PCA basis for reduced-rank regression.",
    )
    parser.add_argument("--mlp_hidden_dim", type=int, default=512)
    parser.add_argument("--mlp_num_layers", type=int, default=2)
    parser.add_argument("--mlp_dropout", type=float, default=0.0)
    parser.add_argument("--mlp_lr", type=float, default=3e-4)
    parser.add_argument("--mlp_weight_decay", type=float, default=1e-4)
    parser.add_argument("--mlp_epochs", type=int, default=300)
    parser.add_argument("--mlp_batch_size", type=int, default=128)
    parser.add_argument("--mlp_val_ratio", type=float, default=0.1)
    parser.add_argument("--mlp_patience", type=int, default=20)
    parser.add_argument("--mlp_min_delta", type=float, default=1e-4)
    parser.add_argument("--roi_graph_hidden_dim", type=int, default=256)
    parser.add_argument("--roi_graph_dropout", type=float, default=0.1)
    parser.add_argument("--roi_joint_hidden_dim", type=int, default=256)
    parser.add_argument("--roi_joint_dropout", type=float, default=0.1)
    parser.add_argument("--roi_joint_gate_loss_weight", type=float, default=0.5)
    parser.add_argument("--roi_joint_gate_temperature", type=float, default=1.0)
    parser.add_argument("--roi_joint_gate_min", type=float, default=0.5)
    parser.add_argument("--roi_joint_gate_max", type=float, default=1.5)
    parser.add_argument("--roi_gate_teacher_checkpoint", type=str, default=None)
    parser.add_argument("--roi_gate_teacher_targets", nargs="+", default=["text", "image", "blurry"], choices=["text", "image", "blurry"])
    parser.add_argument("--roi_gate_teacher_drop_scale", type=float, default=0.0)
    parser.add_argument("--num_images_per_sample", type=int, default=16)
    parser.add_argument("--gen_rep", type=int, default=10)
    parser.add_argument("--num_trial_reps", type=int, default=16)
    parser.add_argument("--strength", type=float, default=0.70)
    parser.add_argument("--textstrength", type=float, default=0.5)
    parser.add_argument("--caption_type", type=str, default="medium", choices=["coco", "short", "medium", "schmedium"])
    parser.add_argument("--criteria", type=str, default="all", choices=["all", "image", "caption"])
    parser.add_argument("--raw_path", type=str, default="raw_outputs")
    parser.add_argument("--all_recons_path", type=str, default=None)
    parser.add_argument(
        "--force",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Rerun stages even if their expected output files already exist.",
    )
    parser.add_argument("--prompt_caption_max_length", type=int, default=20)
    parser.add_argument("--recon_caption_max_length", type=int, default=50)
    parser.add_argument("--normalize_preds", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dual_guidance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prompt_recon", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--blurry_recon", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--retrieval", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_raw", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile_models", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--filter_contrast", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--filter_sharpness", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--twopass_semantic_structure",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run a two-pass semantic/structure reconstruction schedule during inference.",
    )
    parser.add_argument("--twopass_td_textstrength", type=float, default=0.7)
    parser.add_argument("--twopass_td_strength", type=float, default=0.55)
    parser.add_argument("--twopass_bu_textstrength", type=float, default=0.25)
    parser.add_argument("--twopass_bu_strength", type=float, default=0.35)
    parser.add_argument("--twopass_blur_mix", type=float, default=0.3)
    parser.add_argument(
        "--adaptive_tradeoff_inference",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Generate semantic-heavy / balanced / blurry-heavy candidates and pick the best reconstruction.",
    )
    parser.add_argument("--adaptive_sem_textstrength", type=float, default=0.85)
    parser.add_argument("--adaptive_sem_strength", type=float, default=0.45)
    parser.add_argument("--adaptive_bal_textstrength", type=float, default=0.65)
    parser.add_argument("--adaptive_bal_strength", type=float, default=0.50)
    parser.add_argument("--adaptive_blu_textstrength", type=float, default=0.40)
    parser.add_argument("--adaptive_blu_strength", type=float, default=0.60)
    parser.add_argument(
        "--gap_soft_targets",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable uncertainty-aware target softening using a frozen source checkpoint as a gap proxy.",
    )
    parser.add_argument(
        "--gap_source_checkpoint",
        type=str,
        default=None,
        help="Checkpoint name used to estimate brain-to-target uncertainty for gap-aware target softening.",
    )
    parser.add_argument(
        "--gap_soften_targets",
        nargs="+",
        default=["image", "blurry", "prompt", "retrieval"],
        choices=["image", "text", "blurry", "prompt", "retrieval"],
        help="Targets whose supervision should be softened toward the source checkpoint predictions.",
    )
    parser.add_argument("--gap_softening_strength", type=float, default=0.35)
    parser.add_argument("--gap_softening_text_weight", type=float, default=0.25)
    parser.add_argument("--gap_softening_image_weight", type=float, default=1.0)
    parser.add_argument("--gap_softening_blurry_weight", type=float, default=0.75)
    parser.add_argument("--gap_softening_prompt_weight", type=float, default=0.30)
    parser.add_argument("--gap_softening_retrieval_weight", type=float, default=0.35)
    parser.add_argument("--gap_uncertainty_text_weight", type=float, default=0.4)
    parser.add_argument("--gap_uncertainty_image_weight", type=float, default=0.4)
    parser.add_argument("--gap_uncertainty_blurry_weight", type=float, default=0.2)
    parser.add_argument(
        "--roi_profile_target_shaping",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply ROI-profile-conditioned target shaping to augmented rows based on early/mid/high dropout severity.",
    )
    parser.add_argument(
        "--roi_profile_source_checkpoint",
        type=str,
        default=None,
        help="Checkpoint name used to generate source predictions for ROI-profile-conditioned target shaping.",
    )
    parser.add_argument("--roi_profile_target_strength", type=float, default=0.35)
    parser.add_argument("--roi_profile_text_alpha", type=float, default=0.20)
    parser.add_argument("--roi_profile_prompt_alpha", type=float, default=0.24)
    parser.add_argument("--roi_profile_retrieval_alpha", type=float, default=0.28)
    parser.add_argument("--roi_profile_image_alpha", type=float, default=0.45)
    parser.add_argument("--roi_profile_blurry_alpha", type=float, default=0.60)
    parser.add_argument(
        "--hier_uncertainty_prior",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply a hierarchical uncertainty prior that combines ROI severity with source-model uncertainty and cross-head inconsistency.",
    )
    parser.add_argument(
        "--hier_uncertainty_source_checkpoint",
        type=str,
        default=None,
        help="Checkpoint name used to estimate source-model uncertainty for the hierarchical uncertainty prior.",
    )
    parser.add_argument("--hier_uncertainty_strength", type=float, default=0.40)
    parser.add_argument("--hier_uncertainty_text_alpha", type=float, default=0.18)
    parser.add_argument("--hier_uncertainty_prompt_alpha", type=float, default=0.22)
    parser.add_argument("--hier_uncertainty_retrieval_alpha", type=float, default=0.26)
    parser.add_argument("--hier_uncertainty_image_alpha", type=float, default=0.38)
    parser.add_argument("--hier_uncertainty_blurry_alpha", type=float, default=0.50)
    parser.add_argument("--hier_uncertainty_cross_weight", type=float, default=0.30)
    parser.add_argument("--hier_uncertainty_high_weight", type=float, default=0.35)
    parser.add_argument("--hier_uncertainty_mid_weight", type=float, default=0.35)
    parser.add_argument("--hier_uncertainty_low_weight", type=float, default=0.40)
    parser.add_argument(
        "--train_targets",
        nargs="+",
        default=["all"],
        choices=base.TRAIN_TARGET_CHOICES,
        help="Which trainable targets to fit during the train stage.",
    )
    parser.add_argument(
        "--semantic_first_target",
        type=str,
        default="none",
        choices=["none", "text", "prompt", "retrieval"],
        help="Optional semantic target to predict first and concatenate back into downstream decoder inputs.",
    )
    parser.add_argument(
        "--semantic_first_downstream_targets",
        nargs="+",
        default=["image", "blurry"],
        choices=base.TRAIN_TARGET_CHOICES[1:],
        help="Targets that should consume the semantic-first augmented input.",
    )
    parser.add_argument(
        "--semantic_first_reduce",
        type=str,
        default="mean",
        choices=["mean", "flatten"],
        help="How to reduce the semantic prediction before concatenating it back into downstream decoder inputs.",
    )
    parser.add_argument(
        "--topdown_residual_source_strategy",
        type=str,
        default="none",
        choices=base.TOPDOWN_SOURCE_CHOICES,
        help="Optional ROI source used to build a coarse top-down decoder before residual refinement.",
    )
    parser.add_argument(
        "--topdown_residual_downstream_targets",
        nargs="+",
        default=["image", "blurry"],
        choices=base.TRAIN_TARGET_CHOICES[1:],
        help="Targets that should use top-down residual decoding.",
    )
    parser.add_argument(
        "--topdown_residual_semantic_target",
        type=str,
        default="text",
        choices=["text", "prompt", "retrieval"],
        help="Semantic target predicted from the top-down ROI source before residual refinement.",
    )
    parser.add_argument(
        "--topdown_residual_semantic_reduce",
        type=str,
        default="mean",
        choices=["mean", "flatten"],
        help="How to reduce the top-down semantic prediction before concatenating it into the residual decoder input.",
    )
    parser.add_argument(
        "--late_fusion_source_strategy",
        type=str,
        default="none",
        choices=base.TOPDOWN_SOURCE_CHOICES,
        help="Optional ROI source used to build the semantic late-fusion branch.",
    )
    parser.add_argument(
        "--late_fusion_downstream_targets",
        nargs="+",
        default=["image"],
        choices=base.TRAIN_TARGET_CHOICES[1:],
        help="Targets that should use late fusion with a semantic branch.",
    )
    parser.add_argument(
        "--late_fusion_semantic_target",
        type=str,
        default="text",
        choices=["text", "prompt", "retrieval"],
        help="Semantic target predicted from the late-fusion ROI source.",
    )
    parser.add_argument(
        "--late_fusion_reduce",
        type=str,
        default="mean",
        choices=["mean", "flatten"],
        help="How to reduce the late-fusion semantic prediction before feeding it into the semantic branch.",
    )
    parser.add_argument("--late_fusion_alpha", type=float, default=0.8, help="Weight for the base branch in late fusion.")
    parser.add_argument("--late_fusion_beta", type=float, default=0.2, help="Weight for the semantic branch in late fusion.")
    parser.add_argument(
        "--bipath_hierarchical",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable the minimal bi-path hierarchical ridge decoder for image prediction.",
    )
    parser.add_argument(
        "--bipath_bu_source_strategy",
        type=str,
        default="all",
        choices=base.TOPDOWN_SOURCE_CHOICES,
        help="ROI source used for the bottom-up image branch.",
    )
    parser.add_argument(
        "--bipath_td_source_strategy",
        type=str,
        default="only_high",
        choices=base.TOPDOWN_SOURCE_CHOICES,
        help="ROI source used to seed the top-down image branch.",
    )
    parser.add_argument(
        "--bipath_image_alpha",
        type=float,
        default=0.6,
        help="Fusion weight for the bottom-up image branch. The top-down branch uses 1-alpha.",
    )
    parser.add_argument(
        "--bipath_td_semantic_target",
        type=str,
        default="text",
        choices=["text", "prompt", "retrieval"],
        help="Semantic target used to seed the top-down branch.",
    )
    parser.add_argument(
        "--bipath_reduce",
        type=str,
        default="mean",
        choices=["mean", "flatten"],
        help="How to reduce intermediate bipath predictions before feeding them into the next ridge stage.",
    )
    parser.add_argument(
        "--bipath_td_correction_scale",
        type=float,
        default=0.3,
        help="Scale for the early-ROI correction term in the top-down image branch.",
    )
    parser.add_argument(
        "--iterrefine_text_image",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable iterative refinement for text+image with bottom-up and top-down ridge stages.",
    )
    parser.add_argument(
        "--iterrefine_targets",
        nargs="+",
        default=["text", "image", "blurry"],
        choices=["text", "image", "blurry"],
        help="Targets that should use iterative refinement; omitted targets fall back to the standard encoder path.",
    )
    parser.add_argument(
        "--iterrefine_reduce",
        type=str,
        default="mean",
        choices=["mean", "flatten"],
        help="How to reduce iterative-refinement intermediate predictions before the next stage.",
    )
    parser.add_argument(
        "--iterrefine_text_alpha",
        type=float,
        default=0.2,
        help="Bottom-up fusion weight for the refined text head.",
    )
    parser.add_argument(
        "--iterrefine_image_alpha",
        type=float,
        default=0.6,
        help="Bottom-up fusion weight for the refined image head.",
    )
    parser.add_argument(
        "--iterrefine_blurry_alpha",
        type=float,
        default=0.9,
        help="Bottom-up fusion weight for the refined blurry head.",
    )
    parser.add_argument(
        "--iterrefine_text_noise_std",
        type=float,
        default=0.01,
        help="Structured latent noise std for the text head during iterative refinement.",
    )
    parser.add_argument(
        "--iterrefine_image_noise_std",
        type=float,
        default=0.03,
        help="Structured latent noise std for the image head during iterative refinement.",
    )
    parser.add_argument(
        "--iterrefine_blurry_noise_std",
        type=float,
        default=0.01,
        help="Structured latent noise std for the blurry head during iterative refinement.",
    )
    parser.add_argument(
        "--iterrefine_noise_inference_scale",
        type=float,
        default=0.0,
        help="Optional scaling applied to iterative-refinement latent noise at inference time.",
    )
    parser.add_argument(
        "--roi_strategy",
        type=str,
        default="all",
        choices=ROI_STRATEGY_CHOICES,
        help="Deterministic ROI selection to apply to the input voxels.",
    )
    parser.add_argument(
        "--roi_projection",
        type=str,
        default="none",
        choices=ROI_PROJECTION_CHOICES,
        help="Optional linear ROI-wise projection to apply after ROI selection and before ridge.",
    )
    parser.add_argument("--roi_gate_early", type=float, default=1.0, help="Scalar gate applied to early ROI voxels.")
    parser.add_argument("--roi_gate_mid", type=float, default=1.0, help="Scalar gate applied to mid ROI voxels.")
    parser.add_argument("--roi_gate_high", type=float, default=1.0, help="Scalar gate applied to high ROI voxels.")
    parser.add_argument("--roi_gate_other", type=float, default=1.0, help="Scalar gate applied to other ROI voxels.")
    parser.add_argument(
        "--learned_roi_gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Load a trained ROI gate predictor and apply sample-wise early/mid/high gates before encoding.",
    )
    parser.add_argument(
        "--learned_roi_gate_checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint folder to load roi_gate_state.pkl from. Defaults to checkpoint_name/model_name.",
    )
    parser.add_argument(
        "--learned_roi_gate_dominant_boost",
        type=float,
        default=1.0,
        help=(
            "Optional multiplicative boost applied to the per-sample dominant learned ROI gate "
            "entry before renormalization. Values > 1 make the winning ROI more dominant."
        ),
    )
    parser.add_argument(
        "--use_generation_gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use a trained ROI gate predictor to derive inference-time semantic and structure controls for reconstruction.",
    )
    parser.add_argument(
        "--generation_gate_checkpoint",
        type=str,
        default=None,
        help="Checkpoint folder to load roi_gate_state.pkl from for generation-time gate control.",
    )
    parser.add_argument("--gate_semantic_high_weight", type=float, default=1.2)
    parser.add_argument("--gate_semantic_mid_weight", type=float, default=0.35)
    parser.add_argument("--gate_semantic_early_weight", type=float, default=0.90)
    parser.add_argument("--gate_structure_early_weight", type=float, default=1.0)
    parser.add_argument("--gate_structure_mid_weight", type=float, default=0.20)
    parser.add_argument("--gate_structure_high_weight", type=float, default=1.15)
    parser.add_argument("--gate_min_text_strength", type=float, default=0.45)
    parser.add_argument("--gate_max_text_strength", type=float, default=0.95)
    parser.add_argument("--gate_min_image_strength", type=float, default=0.45)
    parser.add_argument("--gate_max_image_strength", type=float, default=0.92)
    parser.add_argument("--gate_mid_image_bonus", type=float, default=0.20)
    parser.add_argument("--gate_min_stage_c_strength", type=float, default=0.45)
    parser.add_argument("--gate_max_stage_c_strength", type=float, default=0.82)
    parser.add_argument("--gate_min_structure_strength", type=float, default=0.12)
    parser.add_argument("--gate_max_structure_strength", type=float, default=0.72)
    parser.add_argument(
        "--use_gate_policy_interpolation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Interpolate between a structure-preserving policy and a semantic-enhanced policy using sample-wise ROI gate scores.",
    )
    parser.add_argument(
        "--gate_policy_alpha_source",
        type=str,
        default="high_minus_early",
        choices=["high_minus_early", "high"],
        help="Which gate-derived score to map into the interpolation coefficient a.",
    )
    parser.add_argument("--gate_policy_alpha_low", type=float, default=-0.25)
    parser.add_argument("--gate_policy_alpha_high", type=float, default=0.25)
    parser.add_argument("--gate_policy_text_base", type=float, default=0.50)
    parser.add_argument("--gate_policy_text_sem", type=float, default=0.95)
    parser.add_argument("--gate_policy_image_base", type=float, default=0.50)
    parser.add_argument("--gate_policy_image_sem", type=float, default=0.92)
    parser.add_argument("--gate_policy_stage_c_base", type=float, default=0.50)
    parser.add_argument("--gate_policy_stage_c_sem", type=float, default=0.88)
    parser.add_argument("--gate_policy_structure_base", type=float, default=1.00)
    parser.add_argument("--gate_policy_structure_sem", type=float, default=0.15)
    parser.add_argument("--early_pca_ratio", type=float, default=0.5)
    parser.add_argument("--mid_pca_ratio", type=float, default=0.75)
    parser.add_argument("--high_pca_ratio", type=float, default=1.0)
    parser.add_argument("--other_pca_ratio", type=float, default=1.0)
    parser.add_argument("--roi_pca_max_components", type=int, default=512)
    parser.add_argument("--roi_pls_target", type=str, default="image", choices=base.TRAIN_TARGET_CHOICES[1:])
    parser.add_argument("--roi_projection_fit_max_samples", type=int, default=10000)
    parser.add_argument(
        "--hierarchical_dropout",
        type=str,
        default="none",
        choices=HIERARCHICAL_DROPOUT_CHOICES,
        help="Sample-wise group dropout for ROI bundles during train only.",
    )
    parser.add_argument(
        "--hierarchical_dropout_prob",
        type=float,
        default=0.0,
        help="Probability of dropping one ROI bundle for a training sample.",
    )
    parser.add_argument(
        "--mid_weaken_factor",
        type=float,
        default=0.5,
        help="Scaling factor for the mid ROI in partial-drop patterns.",
    )
    parser.add_argument(
        "--attenuation_apply_prob",
        type=float,
        default=1.0,
        help="Probability of applying ROI attenuation to a training sample when hierarchical_dropout=roi_attenuation.",
    )
    parser.add_argument(
        "--biased_dropout_profiles",
        nargs="+",
        default=[
            "1.0,1.0,1.0",
            "0.3,0.8,1.0",
            "0.0,0.6,1.0",
            "0.0,0.0,1.0",
            "0.5,0.5,1.0",
        ],
        help=(
            "Space-separated early,mid,high scaling triplets for hierarchical_dropout=biased_hierarchical. "
            'Example: --biased_dropout_profiles "1.0,1.0,1.0" "0.3,0.8,1.0"'
        ),
    )
    parser.add_argument(
        "--biased_dropout_profile_probs",
        nargs="+",
        type=float,
        default=[0.30, 0.30, 0.20, 0.10, 0.10],
        help=(
            "Space-separated probabilities corresponding to --biased_dropout_profiles for "
            "hierarchical_dropout=biased_hierarchical."
        ),
    )
    parser.add_argument(
        "--preserve_clean_vision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "When hierarchical dropout is used, keep the original clean training rows and append "
            "perturbed copies instead of replacing all rows. This helps preserve baseline vision decoding."
        ),
    )
    parser.add_argument(
        "--roi_subspace_augment_prob",
        type=float,
        default=0.0,
        help=(
            "Probability of applying ROI-internal low-rank subspace augmentation to a perturbed training row. "
            "This uses vision-only train data and never uses imagery supervision."
        ),
    )
    parser.add_argument(
        "--roi_subspace_rank",
        type=int,
        default=8,
        help="Number of PCA dimensions per ROI group used for low-rank subspace augmentation.",
    )
    parser.add_argument(
        "--roi_rotation_strength",
        type=float,
        default=0.0,
        help=(
            "Interpolation strength between the original ROI low-rank scores and a randomly rotated version "
            "of those scores. 0 keeps the original basis; 1 fully uses the random rotation."
        ),
    )
    parser.add_argument(
        "--roi_mix_strength",
        type=float,
        default=0.0,
        help=(
            "Interpolation strength for mixing a row's ROI low-rank scores with another vision training row "
            "from the same ROI subspace. 0 disables mixing."
        ),
    )
    parser.add_argument(
        "--roi_bottleneck_augment_prob",
        type=float,
        default=0.0,
        help=(
            "Probability of applying hierarchy-aware ROI low-rank bottleneck augmentation to a perturbed "
            "training row. This is source-free and uses only vision training statistics."
        ),
    )
    parser.add_argument(
        "--roi_bottleneck_rank",
        type=int,
        default=16,
        help="Maximum PCA dimensions per ROI group used to build the hierarchy-aware bottleneck basis.",
    )
    parser.add_argument(
        "--roi_bottleneck_early_keep_ratio",
        type=float,
        default=0.25,
        help="Fraction of low-rank dimensions kept for early ROI during bottleneck augmentation.",
    )
    parser.add_argument(
        "--roi_bottleneck_mid_keep_ratio",
        type=float,
        default=0.50,
        help="Fraction of low-rank dimensions kept for mid ROI during bottleneck augmentation.",
    )
    parser.add_argument(
        "--roi_bottleneck_high_keep_ratio",
        type=float,
        default=0.85,
        help="Fraction of low-rank dimensions kept for high ROI during bottleneck augmentation.",
    )
    parser.add_argument(
        "--roi_bottleneck_residual_scale",
        type=float,
        default=0.15,
        help=(
            "Residual scale applied to activity outside the retained low-rank bottleneck. Smaller values "
            "force the model to rely more on coarse shared structure."
        ),
    )
    parser.add_argument(
        "--roi_bottleneck_mix_strength",
        type=float,
        default=0.15,
        help=(
            "Optional interpolation strength for mixing retained bottleneck scores with another vision row "
            "from the same ROI group."
        ),
    )
    parser.add_argument(
        "--roi_bottleneck_noise_std",
        type=float,
        default=0.0,
        help="Optional Gaussian noise std applied to retained bottleneck scores during augmentation.",
    )
    parser.add_argument(
        "--nsd_root",
        type=str,
        default=None,
        help="Optional NSD root containing ppdata/ and freesurfer/ for ROI files.",
    )
    return parser.parse_args()


def build_roi_tag(args):
    parts = []
    if args.roi_strategy != "all":
        parts.append(args.roi_strategy.replace("only_", ""))
    if args.roi_projection in {"pca", "pls"}:
        parts.append(
            f"{args.roi_projection}"
            f"_e{int(round(args.early_pca_ratio * 100))}"
            f"_m{int(round(args.mid_pca_ratio * 100))}"
            f"_h{int(round(args.high_pca_ratio * 100))}"
            f"_o{int(round(args.other_pca_ratio * 100))}"
            f"_k{args.roi_pca_max_components}"
        )
        if args.roi_projection == "pls":
            parts.append(f"t_{args.roi_pls_target}")
    gate_values = (args.roi_gate_early, args.roi_gate_mid, args.roi_gate_high, args.roi_gate_other)
    if any(abs(value - 1.0) > 1e-8 for value in gate_values):
        gate_parts = []
        for label, value in zip(("E", "M", "H", "O"), gate_values):
            gate_parts.append(f"{label}{str(value).replace('.', 'p')}")
        parts.append("gate_" + "_".join(gate_parts))
    if getattr(args, "semantic_first_target", "none") != "none":
        downstream = "".join(sorted(target[0].upper() for target in args.semantic_first_downstream_targets))
        parts.append(f"semfirst_{args.semantic_first_target}_{args.semantic_first_reduce}_to_{downstream}")
    if getattr(args, "topdown_residual_source_strategy", "none") != "none":
        downstream = "".join(sorted(target[0].upper() for target in args.topdown_residual_downstream_targets))
        source = args.topdown_residual_source_strategy.replace("only_", "")
        parts.append(
            f"topres_{source}_{args.topdown_residual_semantic_target}_{args.topdown_residual_semantic_reduce}_to_{downstream}"
        )
    if getattr(args, "late_fusion_source_strategy", "none") != "none":
        downstream = "".join(sorted(target[0].upper() for target in args.late_fusion_downstream_targets))
        source = args.late_fusion_source_strategy.replace("only_", "")
        alpha = str(args.late_fusion_alpha).replace(".", "p")
        beta = str(args.late_fusion_beta).replace(".", "p")
        parts.append(
            f"latefuse_{source}_{args.late_fusion_semantic_target}_{args.late_fusion_reduce}_to_{downstream}_a{alpha}_b{beta}"
        )
    if getattr(args, "bipath_hierarchical", False):
        bu_source = args.bipath_bu_source_strategy.replace("only_", "")
        td_source = args.bipath_td_source_strategy.replace("only_", "")
        alpha = str(args.bipath_image_alpha).replace(".", "p")
        corr = str(args.bipath_td_correction_scale).replace(".", "p")
        parts.append(
            f"bipath_bu{bu_source}_td{td_source}_{args.bipath_td_semantic_target}_{args.bipath_reduce}_a{alpha}_c{corr}"
        )
    if getattr(args, "iterrefine_text_image", False):
        text_alpha = str(args.iterrefine_text_alpha).replace(".", "p")
        image_alpha = str(args.iterrefine_image_alpha).replace(".", "p")
        text_noise = str(args.iterrefine_text_noise_std).replace(".", "p")
        image_noise = str(args.iterrefine_image_noise_std).replace(".", "p")
        iter_targets = set(base.get_iterrefine_targets(args))
        iter_tag = f"iterrefine_{args.iterrefine_reduce}_at{text_alpha}_ai{image_alpha}_nt{text_noise}_ni{image_noise}"
        if "blurry" in iter_targets:
            blurry_alpha = str(args.iterrefine_blurry_alpha).replace(".", "p")
            blurry_noise = str(args.iterrefine_blurry_noise_std).replace(".", "p")
            iter_tag = f"{iter_tag}_ab{blurry_alpha}_nb{blurry_noise}"
        if iter_targets != {"text", "image", "blurry"}:
            initials = "".join(target[0] for target in base.get_iterrefine_targets(args))
            iter_tag = f"{iter_tag}_tg{initials}"
        parts.append(iter_tag)
    if args.hierarchical_dropout == "roi_attenuation" and args.attenuation_apply_prob > 0:
        prob = str(args.attenuation_apply_prob).replace(".", "p")
        parts.append(f"{args.hierarchical_dropout}_{prob}")
    elif args.hierarchical_dropout == "biased_hierarchical":
        parts.append(args.hierarchical_dropout)
    elif args.hierarchical_dropout != "none" and args.hierarchical_dropout_prob > 0:
        prob = str(args.hierarchical_dropout_prob).replace(".", "p")
        parts.append(f"{args.hierarchical_dropout}_{prob}")
    if (
        args.roi_subspace_augment_prob > 0
        and (args.roi_rotation_strength > 0 or args.roi_mix_strength > 0)
    ):
        prob = str(args.roi_subspace_augment_prob).replace(".", "p")
        rot = str(args.roi_rotation_strength).replace(".", "p")
        mix = str(args.roi_mix_strength).replace(".", "p")
        parts.append(f"subspaceaug_{prob}_r{args.roi_subspace_rank}_rot{rot}_mix{mix}")
    if args.roi_bottleneck_augment_prob > 0:
        prob = str(args.roi_bottleneck_augment_prob).replace(".", "p")
        early = str(args.roi_bottleneck_early_keep_ratio).replace(".", "p")
        mid = str(args.roi_bottleneck_mid_keep_ratio).replace(".", "p")
        high = str(args.roi_bottleneck_high_keep_ratio).replace(".", "p")
        parts.append(f"bottleneck_{prob}_r{args.roi_bottleneck_rank}_e{early}_m{mid}_h{high}")
    if getattr(args, "ridge_consistency_lambda", 0.0) > 0:
        consistency = str(args.ridge_consistency_lambda).replace(".", "p")
        parts.append(f"consist_{consistency}")
    return "_".join(parts)


def parse_biased_dropout_config(args):
    if not args.biased_dropout_profiles:
        raise ValueError("biased_hierarchical requires at least one biased dropout profile.")
    if len(args.biased_dropout_profiles) != len(args.biased_dropout_profile_probs):
        raise ValueError(
            "biased_dropout_profiles and biased_dropout_profile_probs must have the same length. "
            f"Got {len(args.biased_dropout_profiles)} profiles and {len(args.biased_dropout_profile_probs)} probabilities."
        )

    parsed_profiles = []
    for raw_profile in args.biased_dropout_profiles:
        parts = [part.strip() for part in raw_profile.split(",")]
        if len(parts) != 3:
            raise ValueError(
                "Each biased dropout profile must contain exactly three comma-separated values "
                f"(early,mid,high). Got: {raw_profile}"
            )
        profile = [float(part) for part in parts]
        if any(scale < 0 for scale in profile):
            raise ValueError(f"Biased dropout scales must be non-negative. Got: {raw_profile}")
        parsed_profiles.append(profile)

    probs = np.asarray(args.biased_dropout_profile_probs, dtype=np.float64)
    if np.any(probs < 0):
        raise ValueError("Biased dropout profile probabilities must be non-negative.")
    prob_sum = probs.sum()
    if prob_sum <= 0:
        raise ValueError("Biased dropout profile probabilities must sum to a positive value.")
    probs = probs / prob_sum

    return np.asarray(parsed_profiles, dtype=np.float32), probs


def resolve_paths(args):
    roi_tag = build_roi_tag(args)
    if roi_tag:
        args.model_name = f"{args.model_name}_{roi_tag}"
        if args.checkpoint_name is None:
            args.checkpoint_name = args.model_name
    return base.resolve_paths(args)


def candidate_nsd_roots(args):
    roots = []
    if args.nsd_root:
        roots.append(Path(args.nsd_root))
    if args.imagery_data_path:
        roots.append(Path(args.imagery_data_path) / "nsddata")
    roots.extend(
        [
            Path(args.data_path) / "nsddata",
        ]
    )
    deduped = []
    seen = set()
    for root in roots:
        if root is None:
            continue
        key = str(root)
        if key not in seen:
            seen.add(key)
            deduped.append(root)
    return deduped


def find_nsd_root(args):
    required = [
        f"ppdata/subj{args.subj:02d}/func1pt8mm/roi/nsdgeneral.nii.gz",
        f"ppdata/subj{args.subj:02d}/func1pt8mm/roi/prf-visualrois.nii.gz",
        f"ppdata/subj{args.subj:02d}/func1pt8mm/roi/Kastner2015.nii.gz",
        f"ppdata/subj{args.subj:02d}/func1pt8mm/roi/floc-faces.nii.gz",
        f"ppdata/subj{args.subj:02d}/func1pt8mm/roi/floc-places.nii.gz",
        f"ppdata/subj{args.subj:02d}/func1pt8mm/roi/floc-bodies.nii.gz",
        f"freesurfer/subj{args.subj:02d}/label/prf-visualrois.mgz.ctab",
    ]
    for root in candidate_nsd_roots(args):
        if all((root / rel).exists() for rel in required):
            return root
    searched = "\n".join(str(root) for root in candidate_nsd_roots(args))
    raise FileNotFoundError(f"Could not find NSD ROI files for subj{args.subj:02d}. Searched:\n{searched}")


def read_ctab(path):
    label_map = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit():
                label_map[int(parts[0])] = parts[1]
    return label_map


def load_subject_roi_masks(args):
    cache_key = (args.subj, find_nsd_root(args))
    if cache_key in _ROI_MASK_CACHE:
        return _ROI_MASK_CACHE[cache_key]

    nsd_root = Path(cache_key[1])
    roi_dir = nsd_root / "ppdata" / f"subj{args.subj:02d}" / "func1pt8mm" / "roi"
    label_dir = nsd_root / "freesurfer" / f"subj{args.subj:02d}" / "label"

    nsd_general = np.nan_to_num(nb.load(roi_dir / "nsdgeneral.nii.gz").get_fdata()) == 1.0
    nsd_general_flat = nsd_general.reshape(-1)

    def feature_mask_for(roi_name, label_names):
        volume = np.nan_to_num(nb.load(roi_dir / f"{roi_name}.nii.gz").get_fdata())
        label_map = read_ctab(label_dir / f"{roi_name}.mgz.ctab")
        label_ids = [label_id for label_id, label_name in label_map.items() if label_name in label_names]
        if not label_ids:
            raise ValueError(f"No labels {sorted(label_names)} found in {label_dir / f'{roi_name}.mgz.ctab'}")
        mask = np.isin(volume, label_ids).reshape(-1) & nsd_general_flat
        return mask[nsd_general_flat]

    early_raw = (
        feature_mask_for("prf-visualrois", {"V1v", "V1d", "V2v", "V2d", "V3v", "V3d"})
        | feature_mask_for("Kastner2015", {"V1v", "V1d", "V2v", "V2d", "V3v", "V3d"})
    )
    mid_raw = (
        feature_mask_for("prf-visualrois", {"hV4"})
        | feature_mask_for("Kastner2015", {"hV4", "VO1", "VO2", "LO1", "LO2", "TO1", "TO2", "V3A", "V3B"})
    )
    high_raw = (
        feature_mask_for("floc-faces", {"OFA", "FFA-1", "FFA-2", "mTL-faces", "aTL-faces"})
        | feature_mask_for("floc-places", {"OPA", "PPA", "RSC"})
        | feature_mask_for("floc-bodies", {"EBA", "FBA-1", "FBA-2", "mTL-bodies"})
        | feature_mask_for("Kastner2015", {"PHC1", "PHC2", "IPS0", "IPS1", "IPS2", "IPS3", "IPS4", "IPS5", "SPL1", "FEF"})
    )

    all_mask = np.ones(int(nsd_general_flat.sum()), dtype=bool)
    early = early_raw.copy()
    mid = mid_raw & ~early
    high = high_raw & ~early & ~mid
    other = ~(early | mid | high)
    mid_high = mid | high
    non_early = all_mask & ~early

    bundle = {
        "all": all_mask,
        "early": early,
        "other": other,
        "mid": mid,
        "high": high,
        "mid_high": mid_high,
        "non_early": non_early,
        "counts": {
            "all": int(all_mask.sum()),
            "early": int(early.sum()),
            "mid": int(mid.sum()),
            "high": int(high.sum()),
            "other": int(other.sum()),
            "mid_high": int(mid_high.sum()),
            "non_early": int(non_early.sum()),
        },
        "nsd_root": nsd_root,
    }
    _ROI_MASK_CACHE[cache_key] = bundle
    return bundle


def get_strategy_mask(roi_masks, strategy):
    if strategy == "all":
        return roi_masks["all"]
    if strategy == "only_early":
        return roi_masks["early"]
    if strategy == "only_mid":
        return roi_masks["mid"]
    if strategy == "only_high":
        return roi_masks["high"]
    if strategy == "only_mid_high":
        return roi_masks["mid_high"]
    if strategy == "only_non_early":
        return roi_masks["non_early"]
    raise ValueError(f"Unsupported roi_strategy: {strategy}")


def apply_roi_strategy(voxels, roi_masks, strategy):
    selection_mask = get_strategy_mask(roi_masks, strategy)
    return voxels[..., selection_mask], {
        "early": roi_masks["early"][selection_mask],
        "mid": roi_masks["mid"][selection_mask],
        "high": roi_masks["high"][selection_mask],
        "other": roi_masks["other"][selection_mask],
        "non_early": roi_masks["non_early"][selection_mask],
    }


def get_topdown_source_inputs(voxels, roi_masks, strategy):
    if strategy == "none":
        return None
    selected, _ = apply_roi_strategy(voxels, roi_masks, strategy)
    return np.asarray(selected, dtype=np.float32)


def apply_roi_gating(voxels, dropout_masks, args):
    is_torch = isinstance(voxels, torch.Tensor)
    if is_torch:
        gated = voxels.clone().to(dtype=torch.float32)
    else:
        gated = np.array(voxels, dtype=np.float32, copy=True)
    static_gate_map = {
        "early": float(args.roi_gate_early),
        "mid": float(args.roi_gate_mid),
        "high": float(args.roi_gate_high),
        "other": float(args.roi_gate_other),
    }
    dynamic_gate_map = None
    dynamic_apply_scale = 1.0
    if getattr(args, "learned_roi_gate", False):
        dynamic_gate_map = predict_learned_roi_gates(gated, dropout_masks, args)
        dynamic_apply_scale = float(dynamic_gate_map.get("_apply_scale", 1.0))

    for group_name, static_scale in static_gate_map.items():
        cols = np.asarray(dropout_masks[group_name], dtype=bool)
        if not cols.any():
            continue
        dynamic_scale = None if dynamic_gate_map is None else dynamic_gate_map.get(group_name)
        if dynamic_scale is None and abs(static_scale - 1.0) <= 1e-8:
            continue
        if is_torch:
            cols_t = torch.as_tensor(cols, dtype=torch.bool, device=gated.device)
            if dynamic_scale is not None:
                scale_t = torch.as_tensor(dynamic_scale, dtype=gated.dtype, device=gated.device)
                if scale_t.ndim == 1:
                    scale_t = scale_t.unsqueeze(-1)
                gated[..., cols_t] *= scale_t * dynamic_apply_scale
            if abs(static_scale - 1.0) > 1e-8:
                gated[..., cols_t] *= static_scale
        else:
            if dynamic_scale is not None:
                gated[..., cols] *= np.asarray(dynamic_scale * dynamic_apply_scale, dtype=np.float32).reshape(-1, 1)
            if abs(static_scale - 1.0) > 1e-8:
                gated[..., cols] *= static_scale
    print(
        "Applied ROI gating: "
        f"early={args.roi_gate_early}, mid={args.roi_gate_mid}, "
        f"high={args.roi_gate_high}, other={args.roi_gate_other}"
    )
    if dynamic_gate_map is not None:
        args.learned_roi_gate_scores = {
            "early": np.asarray(dynamic_gate_map["early"], dtype=np.float32).copy(),
            "mid": np.asarray(dynamic_gate_map["mid"], dtype=np.float32).copy(),
            "high": np.asarray(dynamic_gate_map["high"], dtype=np.float32).copy(),
        }
        print(
            "Applied learned ROI gate: "
            f"early_mean={np.mean(dynamic_gate_map['early']):.4f}, "
            f"mid_mean={np.mean(dynamic_gate_map['mid']):.4f}, "
            f"high_mean={np.mean(dynamic_gate_map['high']):.4f}"
        )
    else:
        args.learned_roi_gate_scores = None
    return gated


def get_roi_gate_state_path(checkpoint_name):
    return WALLBREAKER_ROOT / "train_logs" / checkpoint_name / "roi_gate_state.pkl"


def get_learned_roi_gate_state_path(args):
    checkpoint = getattr(args, "learned_roi_gate_checkpoint", None) or args.checkpoint_name or args.model_name
    return get_roi_gate_state_path(checkpoint)


def get_generation_gate_state_path(args):
    checkpoint = getattr(args, "generation_gate_checkpoint", None) or args.checkpoint_name or args.model_name
    return get_roi_gate_state_path(checkpoint)


def _load_roi_gate_state_cached(args, cache_attr, path):
    cached = getattr(args, cache_attr, None)
    if cached is not None:
        return cached
    if not path.exists():
        raise FileNotFoundError(f"ROI gate state not found: {path}")
    with open(path, "rb") as f:
        state = pickle.load(f)
    setattr(args, cache_attr, state)
    return state


def _predict_roi_gate_simplex_from_state(voxels, dropout_masks, state):
    x_feat = compute_roi_gate_features(voxels, dropout_masks)
    x_norm = (x_feat - state["feature_mean"]) / state["feature_std"]
    pred = x_norm @ state["coef"] + state["intercept"]
    pred = np.clip(pred, 1e-6, None).astype(np.float32, copy=False)
    pred = pred / pred.sum(axis=1, keepdims=True)
    return pred


def load_learned_roi_gate_state(args):
    return _load_roi_gate_state_cached(args, "_learned_roi_gate_state_cache", get_learned_roi_gate_state_path(args))


def load_generation_gate_state(args):
    return _load_roi_gate_state_cached(args, "_generation_gate_state_cache", get_generation_gate_state_path(args))


def compute_roi_gate_features(voxels, dropout_masks):
    x = np.asarray(voxels, dtype=np.float32)
    x_2d = x.reshape(1, -1) if x.ndim == 1 else x.reshape(x.shape[0], -1)
    feature_blocks = []
    for group_name in ("early", "mid", "high"):
        cols = np.asarray(dropout_masks[group_name], dtype=bool)
        group_x = x_2d[:, cols]
        if group_x.shape[1] == 0:
            stats = np.zeros((x_2d.shape[0], 3), dtype=np.float32)
        else:
            mean_abs = np.mean(np.abs(group_x), axis=1, keepdims=True)
            std = np.std(group_x, axis=1, keepdims=True)
            rms = np.sqrt(np.mean(group_x ** 2, axis=1, keepdims=True))
            stats = np.concatenate([mean_abs, std, rms], axis=1).astype(np.float32, copy=False)
        feature_blocks.append(stats)
    return np.concatenate(feature_blocks, axis=1).astype(np.float32, copy=False)


def predict_learned_roi_gates(voxels, dropout_masks, args):
    state = load_learned_roi_gate_state(args)
    pred = _predict_roi_gate_simplex_from_state(voxels, dropout_masks, state)
    dominant_boost = float(getattr(args, "learned_roi_gate_dominant_boost", 1.0))
    if state.get("gate_format") == "simplex":
        if dominant_boost > 1.0:
            dominant_idx = np.argmax(pred, axis=1)
            pred[np.arange(pred.shape[0]), dominant_idx] *= dominant_boost
            pred = pred / pred.sum(axis=1, keepdims=True)
        apply_scale = float(state.get("gate_apply_scale", 3.0))
        return {
            "early": pred[:, 0],
            "mid": pred[:, 1],
            "high": pred[:, 2],
            "_apply_scale": apply_scale,
        }
    pred = np.clip(pred, state["gate_min"], state["gate_max"]).astype(np.float32, copy=False)
    if dominant_boost > 1.0:
        dominant_idx = np.argmax(pred, axis=1)
        pred[np.arange(pred.shape[0]), dominant_idx] *= dominant_boost
    return {
        "early": pred[:, 0],
        "mid": pred[:, 1],
        "high": pred[:, 2],
    }


def prepare_generation_gate_controls(args, voxels, dropout_masks):
    state = load_generation_gate_state(args)
    if state.get("gate_format") != "simplex":
        raise ValueError("Generation gate currently expects a simplex-format ROI gate predictor.")
    gate_probs = _predict_roi_gate_simplex_from_state(voxels, dropout_masks, state)
    gate_map = {
        "early": gate_probs[:, 0].astype(np.float32, copy=False),
        "mid": gate_probs[:, 1].astype(np.float32, copy=False),
        "high": gate_probs[:, 2].astype(np.float32, copy=False),
    }
    args.generation_gate_scores = gate_map
    args.generation_controls = base.compute_generation_controls_from_gate_probs(args, gate_map)


def compute_roi_group_inputs(x, dropout_masks):
    x_np = np.asarray(x, dtype=np.float32)
    return {
        "early": x_np[:, np.asarray(dropout_masks["early"], dtype=bool)],
        "mid": x_np[:, np.asarray(dropout_masks["mid"], dtype=bool)],
        "high": x_np[:, np.asarray(dropout_masks["high"], dtype=bool)],
    }


def compute_teacher_roi_gate_targets(args, x_train, dropout_masks, device):
    source_checkpoint = args.roi_gate_teacher_checkpoint or args.checkpoint_name or args.model_name
    source_args = base.build_gap_source_args(args, source_checkpoint)
    # Teacher gate supervision should come from an existing checkpoint decoder,
    # not from the current student encoder type.
    source_args.encoder_type = "ridge"
    source_args.ridge_backend = getattr(args, "ridge_backend", "torch")
    source_args.ridge_torch_dtype = getattr(args, "ridge_torch_dtype", "float32")
    source_args.weight_decay = getattr(args, "weight_decay", 100000)
    target_names = list(args.roi_gate_teacher_targets)

    clean_preds = {}
    for target_name in target_names:
        pred = base.predict_target_from_voxels(source_args, target_name, x_train, device)
        pred = base.maybe_apply_target_normalization(source_args, target_name, pred)
        clean_preds[target_name] = pred.to(torch.float32).cpu().reshape(len(x_train), -1)

    group_scores = []
    drop_scale = float(args.roi_gate_teacher_drop_scale)
    for group_name in ("early", "mid", "high"):
        x_drop = np.asarray(x_train, dtype=np.float32).copy()
        cols = np.asarray(dropout_masks[group_name], dtype=bool)
        if cols.any():
            x_drop[:, cols] *= drop_scale
        target_diffs = []
        for target_name in target_names:
            pred = base.predict_target_from_voxels(source_args, target_name, x_drop, device)
            pred = base.maybe_apply_target_normalization(source_args, target_name, pred)
            pred = pred.to(torch.float32).cpu().reshape(len(x_train), -1)
            diff = 1.0 - torch.nn.functional.cosine_similarity(clean_preds[target_name], pred, dim=1)
            target_diffs.append(diff)
        group_scores.append(torch.stack(target_diffs, dim=0).mean(dim=0))

    scores = torch.stack(group_scores, dim=1)
    scores = scores.clamp_min(1e-6)
    scores = scores / scores.sum(dim=1, keepdim=True)
    gate_targets = float(args.roi_joint_gate_min) + (
        float(args.roi_joint_gate_max) - float(args.roi_joint_gate_min)
    ) * scores * 3.0
    print(
        "Teacher ROI gate targets: "
        f"early_mean={gate_targets[:,0].mean().item():.4f}, "
        f"mid_mean={gate_targets[:,1].mean().item():.4f}, "
        f"high_mean={gate_targets[:,2].mean().item():.4f}, "
        f"source_checkpoint={source_checkpoint}"
    )
    return gate_targets.numpy().astype(np.float32, copy=False)


def _build_roi_subspace_stats(x_reference, dropout_masks, rank):
    x_ref = np.asarray(x_reference, dtype=np.float32)
    stats = {}
    for group_name in ("early", "mid", "high"):
        cols = np.where(dropout_masks[group_name])[0]
        if len(cols) == 0:
            continue
        group_x = x_ref[:, cols].astype(np.float64, copy=False)
        mean = group_x.mean(axis=0, keepdims=True)
        centered = group_x - mean
        max_rank = int(min(rank, centered.shape[0] - 1, centered.shape[1]))
        if max_rank < 1:
            continue
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        basis = vh[:max_rank].T.astype(np.float32, copy=False)
        partner_scores = (centered @ basis).astype(np.float32, copy=False)
        stats[group_name] = {
            "cols": cols,
            "mean": mean.astype(np.float32, copy=False),
            "basis": basis,
            "partner_scores": partner_scores,
        }
    return stats


def _sample_random_orthogonal_matrix(dim, rng):
    raw = rng.standard_normal((dim, dim))
    q, _ = np.linalg.qr(raw)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q.astype(np.float32, copy=False)


def _apply_roi_subspace_augmentation(x_np, candidate_rows, subspace_stats, args, rng):
    if len(candidate_rows) == 0:
        return
    if args.roi_subspace_augment_prob <= 0:
        return
    if args.roi_rotation_strength <= 0 and args.roi_mix_strength <= 0:
        return

    apply_rows = candidate_rows[rng.random(len(candidate_rows)) < args.roi_subspace_augment_prob]
    if len(apply_rows) == 0:
        return

    for group_name, group_state in subspace_stats.items():
        cols = group_state["cols"]
        group_values = x_np[np.ix_(apply_rows, cols)]
        active_mask = np.linalg.norm(group_values, axis=1) > 1e-6
        if not np.any(active_mask):
            continue

        active_rows = apply_rows[active_mask]
        working = x_np[np.ix_(active_rows, cols)].astype(np.float32, copy=True)
        mean = group_state["mean"]
        basis = group_state["basis"]
        centered = working - mean
        scores = centered @ basis
        residual = centered - (scores @ basis.T)

        if args.roi_rotation_strength > 0:
            rotation = _sample_random_orthogonal_matrix(scores.shape[1], rng)
            rotated_scores = scores @ rotation
            scores = (1.0 - args.roi_rotation_strength) * scores + args.roi_rotation_strength * rotated_scores

        if args.roi_mix_strength > 0 and len(group_state["partner_scores"]) > 0:
            partner_ids = rng.integers(0, len(group_state["partner_scores"]), size=len(active_rows))
            partner_scores = group_state["partner_scores"][partner_ids]
            scores = (1.0 - args.roi_mix_strength) * scores + args.roi_mix_strength * partner_scores

        reconstructed = mean + residual + (scores @ basis.T)
        x_np[np.ix_(active_rows, cols)] = reconstructed.astype(np.float32, copy=False)

    print(
        "Applied ROI subspace augmentation: "
        f"rows={len(apply_rows)} / {len(candidate_rows)}, "
        f"rank={args.roi_subspace_rank}, "
        f"rotation_strength={args.roi_rotation_strength}, "
        f"mix_strength={args.roi_mix_strength}"
    )


def _resolve_bottleneck_keep_dims(total_dims, keep_ratio):
    if total_dims <= 0:
        return 0
    ratio = float(np.clip(keep_ratio, 0.0, 1.0))
    if ratio <= 0:
        return 1
    return int(min(total_dims, max(1, np.ceil(total_dims * ratio))))


def _get_bottleneck_keep_ratio(args, group_name):
    return {
        "early": float(args.roi_bottleneck_early_keep_ratio),
        "mid": float(args.roi_bottleneck_mid_keep_ratio),
        "high": float(args.roi_bottleneck_high_keep_ratio),
    }[group_name]


def _apply_roi_lowrank_bottleneck_augmentation(x_np, candidate_rows, dropout_masks, args, rng):
    if len(candidate_rows) == 0:
        return
    if float(args.roi_bottleneck_augment_prob) <= 0:
        return

    apply_rows = candidate_rows[rng.random(len(candidate_rows)) < float(args.roi_bottleneck_augment_prob)]
    if len(apply_rows) == 0:
        return

    bottleneck_stats = _build_roi_subspace_stats(x_np, dropout_masks, int(args.roi_bottleneck_rank))
    residual_scale = float(np.clip(args.roi_bottleneck_residual_scale, 0.0, 1.0))
    mix_strength = float(np.clip(args.roi_bottleneck_mix_strength, 0.0, 1.0))
    noise_std = float(max(args.roi_bottleneck_noise_std, 0.0))
    keep_summary = {}

    for group_name, group_state in bottleneck_stats.items():
        cols = group_state["cols"]
        group_values = x_np[np.ix_(apply_rows, cols)]
        active_mask = np.linalg.norm(group_values, axis=1) > 1e-6
        if not np.any(active_mask):
            continue

        active_rows = apply_rows[active_mask]
        working = x_np[np.ix_(active_rows, cols)].astype(np.float32, copy=True)
        mean = group_state["mean"]
        basis = group_state["basis"]
        centered = working - mean
        scores = centered @ basis
        residual = centered - (scores @ basis.T)

        keep_dims = _resolve_bottleneck_keep_dims(scores.shape[1], _get_bottleneck_keep_ratio(args, group_name))
        keep_summary[group_name] = keep_dims
        compressed = np.zeros_like(scores, dtype=np.float32)
        compressed[:, :keep_dims] = scores[:, :keep_dims]

        if mix_strength > 0 and len(group_state["partner_scores"]) > 0:
            partner_ids = rng.integers(0, len(group_state["partner_scores"]), size=len(active_rows))
            partner_scores = group_state["partner_scores"][partner_ids].astype(np.float32, copy=False)
            compressed[:, :keep_dims] = (
                (1.0 - mix_strength) * compressed[:, :keep_dims]
                + mix_strength * partner_scores[:, :keep_dims]
            )

        if noise_std > 0:
            compressed[:, :keep_dims] += (
                rng.standard_normal((len(active_rows), keep_dims)).astype(np.float32) * noise_std
            )

        reconstructed = mean + residual_scale * residual + (compressed @ basis.T)
        x_np[np.ix_(active_rows, cols)] = reconstructed.astype(np.float32, copy=False)

    print(
        "Applied ROI low-rank bottleneck augmentation: "
        f"rows={len(apply_rows)} / {len(candidate_rows)}, "
        f"rank={args.roi_bottleneck_rank}, "
        f"keep_dims={keep_summary}, "
        f"residual_scale={residual_scale}, "
        f"mix_strength={mix_strength}, "
        f"noise_std={noise_std}"
    )


def apply_hierarchical_dropout(x_train, dropout_masks, args):
    def finalize_output(x_np, source_indices=None, profile_scales=None):
        if source_indices is None:
            source_indices = np.arange(x_np.shape[0], dtype=np.int64)
        if profile_scales is None:
            profile_scales = np.ones((len(source_indices), 3), dtype=np.float32)
        return (
            torch.from_numpy(x_np),
            np.asarray(source_indices, dtype=np.int64),
            np.asarray(profile_scales, dtype=np.float32),
        )

    if args.hierarchical_dropout == "none":
        x_np = np.asarray(x_train, dtype=np.float32)
        return finalize_output(x_np)
    if args.hierarchical_dropout not in {"roi_attenuation", "biased_hierarchical"} and args.hierarchical_dropout_prob <= 0:
        x_np = np.asarray(x_train, dtype=np.float32)
        return finalize_output(x_np)

    x_np = np.asarray(x_train, dtype=np.float32).copy()
    x_base = np.asarray(x_train, dtype=np.float32)
    rng = np.random.default_rng(args.seed)
    all_rows = np.arange(x_np.shape[0])
    subspace_stats = _build_roi_subspace_stats(x_base, dropout_masks, args.roi_subspace_rank)

    if args.hierarchical_dropout == "biased_hierarchical":
        early_cols = np.where(dropout_masks["early"])[0]
        mid_cols = np.where(dropout_masks["mid"])[0]
        high_cols = np.where(dropout_masks["high"])[0]

        profile_scales, profile_probs = parse_biased_dropout_config(args)
        profile_names = [
            f"profile_{idx}_{profile[0]:g}_{profile[1]:g}_{profile[2]:g}"
            for idx, profile in enumerate(profile_scales)
        ]

        chosen_profiles = rng.choice(len(profile_names), size=x_np.shape[0], p=profile_probs)
        chosen_scales = profile_scales[chosen_profiles]

        if len(early_cols) > 0:
            x_np[:, early_cols] *= chosen_scales[:, 0][:, None]
        if len(mid_cols) > 0:
            x_np[:, mid_cols] *= chosen_scales[:, 1][:, None]
        if len(high_cols) > 0:
            x_np[:, high_cols] *= chosen_scales[:, 2][:, None]

        counts = {name: int((chosen_profiles == idx).sum()) for idx, name in enumerate(profile_names)}
        modified_rows = np.where(np.any(chosen_scales != 1.0, axis=1))[0]
        print(
            "Applied imagery-biased hierarchical dropout: "
            f"profiles={counts}, "
            f"probs={profile_probs.tolist()}, "
            f"scales={dict(zip(profile_names, profile_scales.tolist()))}"
        )
        _apply_roi_subspace_augmentation(x_np, modified_rows, subspace_stats, args, rng)
        _apply_roi_lowrank_bottleneck_augmentation(x_np, modified_rows, dropout_masks, args, rng)
        if args.preserve_clean_vision and len(modified_rows) > 0:
            augmented = np.concatenate([np.asarray(x_train, dtype=np.float32), x_np[modified_rows]], axis=0)
            source_indices = np.concatenate([all_rows, modified_rows], axis=0)
            output_profile_scales = np.concatenate(
                [
                    np.ones((len(all_rows), 3), dtype=np.float32),
                    chosen_scales[modified_rows].astype(np.float32, copy=False),
                ],
                axis=0,
            )
            print(
                "Preserved clean vision rows and appended biased-dropout copies: "
                f"clean_rows={len(all_rows)}, augmented_rows={len(modified_rows)}, total_rows={len(source_indices)}"
            )
            return finalize_output(augmented, source_indices, output_profile_scales)
        return finalize_output(x_np, profile_scales=chosen_scales)

    if args.hierarchical_dropout == "roi_attenuation":
        apply_rows = all_rows[rng.random(x_np.shape[0]) < args.attenuation_apply_prob]
        if len(apply_rows) == 0:
            x_base = np.asarray(x_train, dtype=np.float32)
            return finalize_output(x_base)

        early_cols = np.where(dropout_masks["early"])[0]
        mid_cols = np.where(dropout_masks["mid"])[0]
        high_cols = np.where(dropout_masks["high"])[0]

        early_levels = np.array([1.0, 0.5, 0.2, 0.0], dtype=np.float32)
        mid_levels = np.array([1.0, 0.7, 0.4, 0.0], dtype=np.float32)
        high_levels = np.array([1.0, 0.9, 0.7], dtype=np.float32)

        # Bias the sampling so early is most likely to be attenuated, mid next, high least.
        early_probs = np.array([0.15, 0.25, 0.30, 0.30], dtype=np.float64)
        mid_probs = np.array([0.30, 0.30, 0.25, 0.15], dtype=np.float64)
        high_probs = np.array([0.55, 0.30, 0.15], dtype=np.float64)

        early_scales = rng.choice(early_levels, size=len(apply_rows), p=early_probs)
        mid_scales = rng.choice(mid_levels, size=len(apply_rows), p=mid_probs)
        high_scales = rng.choice(high_levels, size=len(apply_rows), p=high_probs)

        if len(early_cols) > 0:
            x_np[np.ix_(apply_rows, early_cols)] *= early_scales[:, None]
        if len(mid_cols) > 0:
            x_np[np.ix_(apply_rows, mid_cols)] *= mid_scales[:, None]
        if len(high_cols) > 0:
            x_np[np.ix_(apply_rows, high_cols)] *= high_scales[:, None]

        def summarize(scales):
            unique, counts = np.unique(scales, return_counts=True)
            return {float(k): int(v) for k, v in zip(unique, counts)}

        print(
            "Applied hierarchical ROI attenuation: "
            f"apply_prob={args.attenuation_apply_prob}, "
            f"rows={len(apply_rows)} / {x_np.shape[0]}, "
            f"early={summarize(early_scales)}, "
            f"mid={summarize(mid_scales)}, "
            f"high={summarize(high_scales)}"
        )
        profile_scales = np.ones((x_np.shape[0], 3), dtype=np.float32)
        profile_scales[apply_rows, 0] = early_scales
        profile_scales[apply_rows, 1] = mid_scales
        profile_scales[apply_rows, 2] = high_scales
        return finalize_output(x_np, profile_scales=profile_scales)

    if args.hierarchical_dropout == "five_pattern":
        pattern_names = [
            "keep_all",
            "drop_early",
            "drop_early_weaken_mid",
            "drop_mid",
            "high_only",
        ]
        pattern_ids = np.zeros(x_np.shape[0], dtype=int)
        selected_rows = all_rows[rng.random(x_np.shape[0]) < args.hierarchical_dropout_prob]
        if len(selected_rows) > 0:
            pattern_ids[selected_rows] = rng.integers(1, len(pattern_names), size=len(selected_rows))

        early_cols = np.where(dropout_masks["early"])[0]
        mid_cols = np.where(dropout_masks["mid"])[0]

        rows = np.where(pattern_ids == 1)[0]
        if len(rows) > 0 and len(early_cols) > 0:
            x_np[np.ix_(rows, early_cols)] = 0.0

        rows = np.where(pattern_ids == 2)[0]
        if len(rows) > 0:
            if len(early_cols) > 0:
                x_np[np.ix_(rows, early_cols)] = 0.0
            if len(mid_cols) > 0:
                x_np[np.ix_(rows, mid_cols)] *= args.mid_weaken_factor

        rows = np.where(pattern_ids == 3)[0]
        if len(rows) > 0 and len(mid_cols) > 0:
            x_np[np.ix_(rows, mid_cols)] = 0.0

        rows = np.where(pattern_ids == 4)[0]
        if len(rows) > 0:
            if len(early_cols) > 0:
                x_np[np.ix_(rows, early_cols)] = 0.0
            if len(mid_cols) > 0:
                x_np[np.ix_(rows, mid_cols)] = 0.0

        counts = {name: int((pattern_ids == idx).sum()) for idx, name in enumerate(pattern_names)}
        print(
            "Applied hierarchical ROI dropout: "
            f"mode={args.hierarchical_dropout}, prob={args.hierarchical_dropout_prob}, "
            f"mid_weaken_factor={args.mid_weaken_factor}, counts={counts}"
        )
        modified_rows = np.where(pattern_ids != 0)[0]
        _apply_roi_subspace_augmentation(x_np, modified_rows, subspace_stats, args, rng)
        _apply_roi_lowrank_bottleneck_augmentation(x_np, modified_rows, dropout_masks, args, rng)
        profile_scales = np.ones((x_np.shape[0], 3), dtype=np.float32)
        profile_scales[np.where(pattern_ids == 1)[0], 0] = 0.0
        profile_scales[np.where(pattern_ids == 2)[0], 0] = 0.0
        profile_scales[np.where(pattern_ids == 2)[0], 1] = args.mid_weaken_factor
        profile_scales[np.where(pattern_ids == 3)[0], 1] = 0.0
        profile_scales[np.where(pattern_ids == 4)[0], 0] = 0.0
        profile_scales[np.where(pattern_ids == 4)[0], 1] = 0.0
        if args.preserve_clean_vision and len(modified_rows) > 0:
            augmented = np.concatenate([np.asarray(x_train, dtype=np.float32), x_np[modified_rows]], axis=0)
            source_indices = np.concatenate([all_rows, modified_rows], axis=0)
            output_profile_scales = np.concatenate(
                [
                    np.ones((len(all_rows), 3), dtype=np.float32),
                    profile_scales[modified_rows].astype(np.float32, copy=False),
                ],
                axis=0,
            )
            print(
                "Preserved clean vision rows and appended five-pattern copies: "
                f"clean_rows={len(all_rows)}, augmented_rows={len(modified_rows)}, total_rows={len(source_indices)}"
            )
            return finalize_output(augmented, source_indices, output_profile_scales)
        return finalize_output(x_np, profile_scales=profile_scales)

    drop_samples = rng.random(x_np.shape[0]) < args.hierarchical_dropout_prob
    sample_ids = np.where(drop_samples)[0]
    if len(sample_ids) == 0:
        x_base = np.asarray(x_train, dtype=np.float32)
        return finalize_output(x_base)

    if args.hierarchical_dropout == "early_non_early":
        group_names = ["early", "non_early"]
    else:
        group_names = ["early", "mid", "high"]

    chosen_groups = rng.integers(0, len(group_names), size=len(sample_ids))
    for group_index, group_name in enumerate(group_names):
        rows = sample_ids[chosen_groups == group_index]
        if len(rows) == 0:
            continue
        cols = np.where(dropout_masks[group_name])[0]
        if len(cols) == 0:
            continue
        x_np[np.ix_(rows, cols)] = 0.0

    print(
        f"Applied hierarchical ROI dropout: mode={args.hierarchical_dropout}, "
        f"prob={args.hierarchical_dropout_prob}, dropped_samples={len(sample_ids)} / {x_np.shape[0]}"
    )
    profile_scales = np.ones((x_np.shape[0], 3), dtype=np.float32)
    for group_index, group_name in enumerate(group_names):
        rows = sample_ids[chosen_groups == group_index]
        if len(rows) == 0:
            continue
        if group_name == "early":
            profile_scales[rows, 0] = 0.0
        elif group_name == "mid":
            profile_scales[rows, 1] = 0.0
        elif group_name == "high":
            profile_scales[rows, 2] = 0.0
        elif group_name == "non_early":
            profile_scales[rows, 1] = 0.0
            profile_scales[rows, 2] = 0.0
    return finalize_output(x_np, profile_scales=profile_scales)


def remap_targets_for_augmented_rows(targets, source_indices):
    remapped = {}
    torch_indices = torch.as_tensor(source_indices, dtype=torch.long)
    for name, spec in targets.items():
        tensor = spec["tensor"]
        if len(tensor) == len(source_indices) and np.array_equal(source_indices, np.arange(len(source_indices))):
            remapped[name] = spec
            continue
        if isinstance(tensor, torch.Tensor):
            new_tensor = tensor.index_select(0, torch_indices)
        else:
            new_tensor = tensor[source_indices]
        new_spec = dict(spec)
        new_spec["tensor"] = new_tensor
        remapped[name] = new_spec
    return remapped


def build_consistency_pairs(source_indices):
    source_indices = np.asarray(source_indices, dtype=np.int64)
    if source_indices.ndim != 1 or len(source_indices) == 0:
        return None

    original_positions = {}
    for position, source_idx in enumerate(source_indices):
        if source_idx not in original_positions:
            original_positions[source_idx] = position

    pairs = []
    for position, source_idx in enumerate(source_indices):
        original_position = original_positions[source_idx]
        if position != original_position:
            pairs.append((original_position, position))
    if not pairs:
        return None
    return np.asarray(pairs, dtype=np.int64)


def _normalize_score_torch(score):
    score = score.to(torch.float32)
    score = score - score.min()
    denom = score.max().clamp_min(1e-6)
    return score / denom


def _compute_hierarchical_uncertainty_components(args, x_train, targets, source_checkpoint, profile_scales, device):
    source_args = base.build_gap_source_args(args, source_checkpoint)
    target_names = [name for name in ("text", "prompt", "retrieval", "image", "blurry") if name in targets]
    source_preds = {}
    for target_name in target_names:
        pred = base.predict_target_from_voxels(source_args, target_name, x_train, device)
        pred = base.maybe_apply_target_normalization(source_args, target_name, pred)
        source_preds[target_name] = pred.to(torch.float32).cpu()

    components = {}
    if "text" in source_preds:
        pred = source_preds["text"].mean(dim=1)
        gt = targets["text"]["tensor"].to(torch.float32).mean(dim=1)
        components["text_err"] = _normalize_score_torch(1.0 - torch.nn.functional.cosine_similarity(pred, gt, dim=1))
    if "prompt" in source_preds:
        pred = source_preds["prompt"].mean(dim=1)
        gt = targets["prompt"]["tensor"].to(torch.float32).mean(dim=1)
        components["prompt_err"] = _normalize_score_torch(1.0 - torch.nn.functional.cosine_similarity(pred, gt, dim=1))
    if "retrieval" in source_preds:
        pred = source_preds["retrieval"].mean(dim=1)
        gt = targets["retrieval"]["tensor"].to(torch.float32).mean(dim=1)
        components["retrieval_err"] = _normalize_score_torch(1.0 - torch.nn.functional.cosine_similarity(pred, gt, dim=1))
    if "image" in source_preds:
        pred = source_preds["image"].flatten(1)
        gt = targets["image"]["tensor"].to(torch.float32).flatten(1)
        components["image_err"] = _normalize_score_torch(1.0 - torch.nn.functional.cosine_similarity(pred, gt, dim=1))
    if "blurry" in source_preds:
        pred = torch.nn.functional.adaptive_avg_pool1d(source_preds["blurry"].unsqueeze(1), 256).squeeze(1)
        gt = torch.nn.functional.adaptive_avg_pool1d(targets["blurry"]["tensor"].to(torch.float32).unsqueeze(1), 256).squeeze(1)
        components["blurry_err"] = _normalize_score_torch(torch.mean((pred - gt) ** 2, dim=1))

    def pairwise_inconsistency(a, b):
        a = a.flatten(1)
        b = b.flatten(1)
        dim = min(a.shape[1], b.shape[1])
        return 1.0 - torch.nn.functional.cosine_similarity(a[:, :dim], b[:, :dim], dim=1)

    cross_terms = []
    if "text" in source_preds and "prompt" in source_preds:
        cross_terms.append(pairwise_inconsistency(source_preds["text"].mean(dim=1), source_preds["prompt"].mean(dim=1)))
    if "text" in source_preds and "image" in source_preds:
        cross_terms.append(pairwise_inconsistency(source_preds["text"].mean(dim=1), source_preds["image"].flatten(1)))
    if "prompt" in source_preds and "retrieval" in source_preds:
        cross_terms.append(pairwise_inconsistency(source_preds["prompt"].mean(dim=1), source_preds["retrieval"].mean(dim=1)))
    if "image" in source_preds and "retrieval" in source_preds:
        cross_terms.append(pairwise_inconsistency(source_preds["image"].flatten(1), source_preds["retrieval"].mean(dim=1)))
    if cross_terms:
        stacked = torch.stack([_normalize_score_torch(term) for term in cross_terms], dim=0)
        components["cross_err"] = stacked.mean(dim=0)
    else:
        components["cross_err"] = torch.zeros(len(profile_scales), dtype=torch.float32)

    profile_scales_t = torch.as_tensor(profile_scales, dtype=torch.float32)
    early_severity = 1.0 - profile_scales_t[:, 0]
    mid_severity = 1.0 - profile_scales_t[:, 1]
    high_severity = 1.0 - profile_scales_t[:, 2]

    high_err_terms = [components[name] for name in ("text_err", "prompt_err", "retrieval_err") if name in components]
    high_err = torch.stack(high_err_terms, dim=0).mean(dim=0) if high_err_terms else torch.zeros_like(early_severity)
    mid_err = components.get("image_err", torch.zeros_like(early_severity))
    low_err = components.get("blurry_err", torch.zeros_like(early_severity))
    cross_err = components["cross_err"]

    prior = {
        "high": _normalize_score_torch(high_severity * high_err),
        "mid": _normalize_score_torch(mid_severity * mid_err),
        "low": _normalize_score_torch(early_severity * low_err),
        "cross": _normalize_score_torch(((early_severity + mid_severity + high_severity) / 3.0) * cross_err),
    }
    return prior, source_preds


def get_projection_state_path(args):
    return args.train_log_dir / "roi_projection_state.pkl"


def get_projection_group_masks(dropout_masks):
    early = np.asarray(dropout_masks["early"], dtype=bool)
    mid = np.asarray(dropout_masks["mid"], dtype=bool)
    high = np.asarray(dropout_masks["high"], dtype=bool)
    other = np.asarray(dropout_masks["other"], dtype=bool)
    return {
        "early": early,
        "mid": mid,
        "high": high,
        "other": other,
    }


def get_group_pca_ratio(args, group_name):
    return {
        "early": args.early_pca_ratio,
        "mid": args.mid_pca_ratio,
        "high": args.high_pca_ratio,
        "other": args.other_pca_ratio,
    }[group_name]


def build_projection_supervision(targets, args):
    if args.roi_pls_target not in targets:
        available = ", ".join(sorted(targets))
        raise ValueError(
            f"roi_pls_target={args.roi_pls_target} not available in selected training targets. Available: {available}"
        )
    y = torch.as_tensor(targets[args.roi_pls_target]["tensor"], dtype=torch.float32)
    y = y.reshape(len(y), -1)
    y = y - y.mean(dim=0, keepdim=True)
    y_std = y.std(dim=0, keepdim=True)
    y_std = torch.where(y_std < 1e-6, torch.ones_like(y_std), y_std)
    y = y / y_std
    return np.asarray(y, dtype=np.float32)


def validate_projection_args(args):
    if args.roi_projection == "none":
        return
    for name in ["early_pca_ratio", "mid_pca_ratio", "high_pca_ratio", "other_pca_ratio"]:
        value = getattr(args, name)
        if value <= 0 or value > 1:
            raise ValueError(f"{name} must be in (0, 1]. Got {value}")
    if args.roi_projection_fit_max_samples <= 0:
        raise ValueError("roi_projection_fit_max_samples must be positive.")
    if args.roi_projection != "none" and args.hierarchical_dropout != "none":
        raise ValueError("roi_projection and hierarchical_dropout are not supported together in this ridge variant.")


def flatten_last_dim(x):
    x_np = np.asarray(x, dtype=np.float32)
    leading_shape = x_np.shape[:-1]
    return x_np.reshape(-1, x_np.shape[-1]), leading_shape


def restore_last_dim(x_flat, leading_shape):
    return x_flat.reshape(*leading_shape, x_flat.shape[-1])


def fit_group_projection(x_group, y_supervision, keep_ratio, seed, max_components, method, max_fit_samples):
    n_samples, n_features = x_group.shape
    if n_features == 0:
        return None, np.zeros((n_samples, 0), dtype=np.float32)

    n_keep = max(1, int(round(n_features * keep_ratio)))
    if max_components > 0:
        n_keep = min(n_keep, max_components)
    n_keep = min(n_keep, n_samples, n_features)
    if y_supervision is not None:
        n_keep = min(n_keep, y_supervision.shape[1])

    if n_keep >= n_features and method == "pca":
        state = {"type": "identity"}
        return state, x_group.astype(np.float32, copy=False)

    fit_x = x_group
    fit_y = y_supervision
    if max_fit_samples > 0 and n_samples > max_fit_samples:
        rng = np.random.default_rng(seed)
        subset = np.sort(rng.choice(n_samples, size=max_fit_samples, replace=False))
        fit_x = x_group[subset]
        if fit_y is not None:
            fit_y = fit_y[subset]

    if method == "pca":
        pca = PCA(n_components=n_keep, svd_solver="randomized", random_state=seed)
        projected = pca.fit_transform(x_group)
        state = {
            "type": "pca",
            "mean": pca.mean_.astype(np.float32),
            "components": pca.components_.astype(np.float32),
            "explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
        }
        return state, projected.astype(np.float32, copy=False)

    if method == "pls":
        if fit_y is None:
            raise ValueError("PLS projection requires supervision targets.")
        pls = PLSRegression(n_components=n_keep, scale=False)
        pls.fit(fit_x, fit_y)
        projected = pls.transform(x_group)
        state = {
            "type": "pls",
            "x_mean": pls._x_mean.astype(np.float32),
            "x_std": pls._x_std.astype(np.float32),
            "x_rotations": pls.x_rotations_.astype(np.float32),
        }
        return state, projected.astype(np.float32, copy=False)

    raise ValueError(f"Unsupported projection method: {method}")


def fit_and_apply_roi_projection(x, dropout_masks, targets, args):
    x_flat, leading_shape = flatten_last_dim(x)
    group_masks = get_projection_group_masks(dropout_masks)
    transformed_groups = []
    projection_state = {"groups": [], "original_dim": int(x_flat.shape[1]), "method": args.roi_projection}
    y_supervision = build_projection_supervision(targets, args) if args.roi_projection == "pls" else None

    for group_name in ["early", "mid", "high", "other"]:
        cols = np.where(group_masks[group_name])[0]
        if len(cols) == 0:
            continue
        group_x = x_flat[:, cols]
        group_state, group_proj = fit_group_projection(
            group_x,
            y_supervision=y_supervision,
            keep_ratio=get_group_pca_ratio(args, group_name),
            seed=args.seed,
            max_components=args.roi_pca_max_components,
            method=args.roi_projection,
            max_fit_samples=args.roi_projection_fit_max_samples,
        )
        projection_state["groups"].append({
            "name": group_name,
            "cols": cols.astype(np.int32),
            "state": group_state,
            "input_dim": int(group_x.shape[1]),
            "output_dim": int(group_proj.shape[1]),
        })
        transformed_groups.append(group_proj)

    if not transformed_groups:
        raise ValueError("ROI projection produced no feature groups.")

    projected = np.concatenate(transformed_groups, axis=1).astype(np.float32, copy=False)
    projection_state["projected_dim"] = int(projected.shape[1])

    with open(get_projection_state_path(args), "wb") as handle:
        pickle.dump(projection_state, handle)

    summary = [f"{g['name']}:{g['input_dim']}->{g['output_dim']}" for g in projection_state["groups"]]
    print(
        f"Applied ROI {args.roi_projection.upper()} projection: "
        f"original_dim={projection_state['original_dim']}, projected_dim={projection_state['projected_dim']}, "
        f"groups={summary}"
    )
    return torch.from_numpy(restore_last_dim(projected, leading_shape))


def apply_saved_roi_projection(x, args):
    state_path = get_projection_state_path(args)
    if not state_path.exists():
        raise FileNotFoundError(f"Missing ROI projection state at {state_path}")
    with open(state_path, "rb") as handle:
        projection_state = pickle.load(handle)

    x_flat, leading_shape = flatten_last_dim(x)
    transformed_groups = []
    for group in projection_state["groups"]:
        cols = group["cols"]
        group_x = x_flat[:, cols]
        group_state = group["state"]
        if group_state["type"] == "identity":
            group_proj = group_x.astype(np.float32, copy=False)
        elif group_state["type"] == "pca":
            mean = group_state["mean"]
            components = group_state["components"]
            group_proj = ((group_x - mean) @ components.T).astype(np.float32, copy=False)
        elif group_state["type"] == "pls":
            x_mean = group_state["x_mean"]
            x_std = group_state["x_std"]
            x_rotations = group_state["x_rotations"]
            x_std = np.where(x_std < 1e-6, 1.0, x_std)
            group_proj = (((group_x - x_mean) / x_std) @ x_rotations).astype(np.float32, copy=False)
        else:
            raise ValueError(f"Unsupported saved projection state type: {group_state['type']}")
        transformed_groups.append(group_proj)

    projected = np.concatenate(transformed_groups, axis=1).astype(np.float32, copy=False)
    return torch.from_numpy(restore_last_dim(projected, leading_shape))


def build_train_targets(args, device):
    x_train, targets = ORIGINAL_BUILD_TRAIN_TARGETS(args, device)
    args.ridge_consistency_pairs = None
    args.topdown_residual_source_train = None
    args.late_fusion_source_train = None
    args.bipath_stage_train = None
    args.iterrefine_stage_train = None
    args.roi_graph_train_inputs = None
    args.roi_joint_train_inputs = None
    roi_masks = load_subject_roi_masks(args)
    if x_train.shape[1] != roi_masks["counts"]["all"]:
        raise ValueError(
            f"ROI mask dimension mismatch: betas have {x_train.shape[1]} voxels but nsdgeneral ROI has {roi_masks['counts']['all']}"
        )

    x_train, dropout_masks = apply_roi_strategy(x_train, roi_masks, args.roi_strategy)
    print(
        f"ROI strategy={args.roi_strategy} for subj{args.subj:02d}: "
        f"all={roi_masks['counts']['all']}, early={roi_masks['counts']['early']}, "
        f"mid={roi_masks['counts']['mid']}, high={roi_masks['counts']['high']}, selected={x_train.shape[1]}"
    )
    x_train = apply_roi_gating(x_train, dropout_masks, args)
    if args.roi_projection != "none":
        x_train = fit_and_apply_roi_projection(x_train, dropout_masks, targets, args)
    x_train, source_indices, profile_scales = apply_hierarchical_dropout(x_train, dropout_masks, args)
    if args.ridge_consistency_lambda > 0:
        args.ridge_consistency_pairs = build_consistency_pairs(source_indices)
        pair_count = 0 if args.ridge_consistency_pairs is None else len(args.ridge_consistency_pairs)
        print(
            f"Consistency regularization enabled: lambda={args.ridge_consistency_lambda}, "
            f"paired_augmented_rows={pair_count}"
        )
    targets = remap_targets_for_augmented_rows(targets, source_indices)
    if getattr(args, "roi_profile_target_shaping", False):
        source_checkpoint = args.roi_profile_source_checkpoint or args.checkpoint_name or args.model_name
        source_args = base.build_gap_source_args(args, source_checkpoint)
        target_names = [name for name in ("text", "prompt", "retrieval", "image", "blurry") if name in targets]
        source_preds = {}
        for target_name in target_names:
            pred = base.predict_target_from_voxels(source_args, target_name, x_train, device)
            pred = base.maybe_apply_target_normalization(source_args, target_name, pred)
            source_preds[target_name] = pred.to(torch.float32).cpu()

        profile_scales_t = torch.as_tensor(profile_scales, dtype=torch.float32)
        early_severity = 1.0 - profile_scales_t[:, 0]
        mid_severity = 1.0 - profile_scales_t[:, 1]
        high_severity = 1.0 - profile_scales_t[:, 2]
        base_strength = float(args.roi_profile_target_strength)
        alpha_map = {
            "text": (high_severity * float(args.roi_profile_text_alpha) * base_strength).clamp(0, 1),
            "prompt": (high_severity * float(args.roi_profile_prompt_alpha) * base_strength).clamp(0, 1),
            "retrieval": (high_severity * float(args.roi_profile_retrieval_alpha) * base_strength).clamp(0, 1),
            "image": (mid_severity * float(args.roi_profile_image_alpha) * base_strength).clamp(0, 1),
            "blurry": (early_severity * float(args.roi_profile_blurry_alpha) * base_strength).clamp(0, 1),
        }
        for target_name in target_names:
            alpha = alpha_map[target_name]
            target_tensor = targets[target_name]["tensor"].to(torch.float32)
            pred_tensor = source_preds[target_name]
            view_shape = [alpha.shape[0]] + [1] * (target_tensor.ndim - 1)
            shaped = (1.0 - alpha.view(*view_shape)) * target_tensor + alpha.view(*view_shape) * pred_tensor
            updated_spec = dict(targets[target_name])
            updated_spec["tensor"] = shaped
            targets[target_name] = updated_spec
        print(
            "Applied ROI-profile-conditioned target shaping: "
            f"source_checkpoint={source_checkpoint}, "
            f"text_alpha_mean={alpha_map['text'].mean().item():.4f}, "
            f"prompt_alpha_mean={alpha_map['prompt'].mean().item() if 'prompt' in alpha_map else 0.0:.4f}, "
            f"retrieval_alpha_mean={alpha_map['retrieval'].mean().item() if 'retrieval' in alpha_map else 0.0:.4f}, "
            f"image_alpha_mean={alpha_map['image'].mean().item():.4f}, "
            f"blurry_alpha_mean={alpha_map['blurry'].mean().item():.4f}"
        )
    if getattr(args, "hier_uncertainty_prior", False):
        source_checkpoint = args.hier_uncertainty_source_checkpoint or args.checkpoint_name or args.model_name
        prior, source_preds = _compute_hierarchical_uncertainty_components(
            args,
            x_train,
            targets,
            source_checkpoint,
            profile_scales,
            device,
        )
        base_strength = float(args.hier_uncertainty_strength)
        cross_weight = float(args.hier_uncertainty_cross_weight)
        alpha_map = {
            "text": (base_strength * (float(args.hier_uncertainty_high_weight) * prior["high"] + cross_weight * prior["cross"]) * float(args.hier_uncertainty_text_alpha)).clamp(0, 1),
            "prompt": (base_strength * (float(args.hier_uncertainty_high_weight) * prior["high"] + cross_weight * prior["cross"]) * float(args.hier_uncertainty_prompt_alpha)).clamp(0, 1),
            "retrieval": (base_strength * (float(args.hier_uncertainty_high_weight) * prior["high"] + cross_weight * prior["cross"]) * float(args.hier_uncertainty_retrieval_alpha)).clamp(0, 1),
            "image": (base_strength * (float(args.hier_uncertainty_mid_weight) * prior["mid"] + cross_weight * prior["cross"]) * float(args.hier_uncertainty_image_alpha)).clamp(0, 1),
            "blurry": (base_strength * (float(args.hier_uncertainty_low_weight) * prior["low"] + 0.5 * cross_weight * prior["cross"]) * float(args.hier_uncertainty_blurry_alpha)).clamp(0, 1),
        }
        for target_name in ("text", "prompt", "retrieval", "image", "blurry"):
            if target_name not in targets or target_name not in source_preds:
                continue
            alpha = alpha_map[target_name]
            target_tensor = targets[target_name]["tensor"].to(torch.float32)
            pred_tensor = source_preds[target_name]
            view_shape = [alpha.shape[0]] + [1] * (target_tensor.ndim - 1)
            shaped = (1.0 - alpha.view(*view_shape)) * target_tensor + alpha.view(*view_shape) * pred_tensor
            updated_spec = dict(targets[target_name])
            updated_spec["tensor"] = shaped
            targets[target_name] = updated_spec
        print(
            "Applied hierarchical uncertainty prior: "
            f"source_checkpoint={source_checkpoint}, "
            f"high_mean={prior['high'].mean().item():.4f}, "
            f"mid_mean={prior['mid'].mean().item():.4f}, "
            f"low_mean={prior['low'].mean().item():.4f}, "
            f"cross_mean={prior['cross'].mean().item():.4f}"
        )

    if base.is_topdown_residual_enabled(args):
        args.topdown_residual_source_train = get_topdown_source_inputs(
            x_train,
            roi_masks,
            args.topdown_residual_source_strategy,
        )
    if base.is_late_fusion_enabled(args):
        args.late_fusion_source_train = get_topdown_source_inputs(
            x_train,
            roi_masks,
            args.late_fusion_source_strategy,
        )
    if base.is_bipath_enabled(args):
        args.bipath_stage_train = {
            "early": get_topdown_source_inputs(x_train, roi_masks, "only_early"),
            "mid": get_topdown_source_inputs(x_train, roi_masks, "only_mid"),
            "high": get_topdown_source_inputs(x_train, roi_masks, "only_high"),
            "bu_final": get_topdown_source_inputs(x_train, roi_masks, args.bipath_bu_source_strategy),
            "td_seed": get_topdown_source_inputs(x_train, roi_masks, args.bipath_td_source_strategy),
        }
    if base.is_iterrefine_enabled(args):
        args.iterrefine_stage_train = {
            "early": get_topdown_source_inputs(x_train, roi_masks, "only_early"),
            "mid": get_topdown_source_inputs(x_train, roi_masks, "only_mid"),
            "high": get_topdown_source_inputs(x_train, roi_masks, "only_high"),
        }
    if args.encoder_type == "roi_gnn":
        if args.roi_strategy != "all":
            raise ValueError("roi_gnn currently requires --roi_strategy all.")
        if args.roi_projection != "none":
            raise ValueError("roi_gnn currently requires --roi_projection none.")
        if args.hierarchical_dropout != "none":
            raise ValueError("roi_gnn currently requires --hierarchical_dropout none.")
        args.roi_graph_train_inputs = {
            "early": get_topdown_source_inputs(x_train, roi_masks, "only_early"),
            "mid": get_topdown_source_inputs(x_train, roi_masks, "only_mid"),
            "high": get_topdown_source_inputs(x_train, roi_masks, "only_high"),
        }
    if args.encoder_type == "roi_joint_mlp":
        if args.roi_strategy != "all":
            raise ValueError("roi_joint_mlp currently requires --roi_strategy all.")
        if args.roi_projection != "none":
            raise ValueError("roi_joint_mlp currently requires --roi_projection none.")
        group_inputs = compute_roi_group_inputs(x_train, dropout_masks)
        gate_targets = compute_teacher_roi_gate_targets(args, x_train, dropout_masks, device)
        args.roi_joint_train_inputs = {
            **group_inputs,
            "gate_targets": gate_targets,
        }
    return x_train, targets


def load_inference_inputs(args):
    voxels, all_images = ORIGINAL_LOAD_INFERENCE_INPUTS(args)
    args.topdown_residual_source_infer = None
    args.late_fusion_source_infer = None
    args.bipath_stage_infer = None
    args.iterrefine_stage_infer = None
    args.roi_graph_infer_inputs = None
    args.roi_joint_infer_inputs = None
    roi_masks = load_subject_roi_masks(args)
    if voxels.shape[-1] != roi_masks["counts"]["all"]:
        raise ValueError(
            f"Inference voxel dimension mismatch: got {voxels.shape[-1]}, expected {roi_masks['counts']['all']}"
        )
    if base.is_topdown_residual_enabled(args):
        topdown_source = get_topdown_source_inputs(voxels, roi_masks, args.topdown_residual_source_strategy)
        args.topdown_residual_source_infer = torch.from_numpy(topdown_source)
    if base.is_late_fusion_enabled(args):
        late_source = get_topdown_source_inputs(voxels, roi_masks, args.late_fusion_source_strategy)
        args.late_fusion_source_infer = torch.from_numpy(late_source)
    if base.is_bipath_enabled(args):
        args.bipath_stage_infer = {
            "early": torch.from_numpy(get_topdown_source_inputs(voxels, roi_masks, "only_early")),
            "mid": torch.from_numpy(get_topdown_source_inputs(voxels, roi_masks, "only_mid")),
            "high": torch.from_numpy(get_topdown_source_inputs(voxels, roi_masks, "only_high")),
            "bu_final": torch.from_numpy(get_topdown_source_inputs(voxels, roi_masks, args.bipath_bu_source_strategy)),
            "td_seed": torch.from_numpy(get_topdown_source_inputs(voxels, roi_masks, args.bipath_td_source_strategy)),
        }
    if base.is_iterrefine_enabled(args):
        args.iterrefine_stage_infer = {
            "early": torch.from_numpy(get_topdown_source_inputs(voxels, roi_masks, "only_early")),
            "mid": torch.from_numpy(get_topdown_source_inputs(voxels, roi_masks, "only_mid")),
            "high": torch.from_numpy(get_topdown_source_inputs(voxels, roi_masks, "only_high")),
        }
    if args.encoder_type == "roi_gnn":
        if args.roi_strategy != "all":
            raise ValueError("roi_gnn currently requires --roi_strategy all.")
        if args.roi_projection != "none":
            raise ValueError("roi_gnn currently requires --roi_projection none.")
        if args.hierarchical_dropout != "none":
            raise ValueError("roi_gnn currently requires --hierarchical_dropout none.")
        args.roi_graph_infer_inputs = {
            "early": get_topdown_source_inputs(voxels, roi_masks, "only_early"),
            "mid": get_topdown_source_inputs(voxels, roi_masks, "only_mid"),
            "high": get_topdown_source_inputs(voxels, roi_masks, "only_high"),
        }
    dropout_masks = None
    if args.roi_strategy != "all":
        voxels, dropout_masks = apply_roi_strategy(voxels, roi_masks, args.roi_strategy)
    else:
        _, dropout_masks = apply_roi_strategy(voxels[:1], roi_masks, args.roi_strategy)
    voxels = apply_roi_gating(voxels, dropout_masks, args)
    if getattr(args, "use_generation_gate", False):
        prepare_generation_gate_controls(args, voxels, dropout_masks)
    if args.encoder_type == "roi_joint_mlp":
        args.roi_joint_infer_inputs = compute_roi_group_inputs(voxels, dropout_masks)
    if args.roi_projection != "none":
        voxels = apply_saved_roi_projection(voxels, args)
    return voxels, all_images


def main():
    args = resolve_paths(parse_args())
    device = base.get_device()
    utils.seed_everything(args.seed)
    validate_projection_args(args)

    base.build_train_targets = build_train_targets
    base.load_inference_inputs = load_inference_inputs

    run_stages = set(args.run)
    if "all" in run_stages:
        run_stages = {"train", "test", "eval"}

    if "train" in run_stages:
        base.run_training(args, device)
    if "test" in run_stages:
        base.run_inference(args, device)
    if "eval" in run_stages:
        base.run_evaluation(args, device)


if __name__ == "__main__":
    main()
