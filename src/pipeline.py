#!/usr/bin/env python
# coding: utf-8

import argparse
import copy
import contextlib
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy as sp
import torch
import torch.nn as nn
from PIL import Image
from PIL import ImageEnhance
from PIL import ImageFilter
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from torchmetrics import PearsonCorrCoef
from torchvision import transforms
from torchvision.models import AlexNet_Weights
from torchvision.models import EfficientNet_B1_Weights
from torchvision.models import Inception_V3_Weights
from torchvision.models import alexnet
from torchvision.models import efficientnet_b1
from torchvision.models import inception_v3
from torchvision.models.feature_extraction import create_feature_extractor
from tqdm import tqdm

import utils
from models import GNet8_Encoder
from dual_path_conditioner import build_dual_path_conditioner
from modeling_git import GitForCausalLMClipEmb
from sc_reconstructor import SC_Reconstructor
from vdvae import VDVAE


torch.backends.cuda.matmul.allow_tf32 = True

IMAGE_EMBEDDING_VARIANT = "stable_cascade"
TEXT_EMBEDDING_VARIANT = "stable_cascade"
RETRIEVAL_EMBEDDING_VARIANT = "stable_cascade_hidden"
LATENT_EMBEDDING_VARIANT = "vdvae"
PROMPT_EMBEDDING_VARIANT = "git"

CLIP_SEQ_DIM = 1
CLIP_EMB_DIM = 768
CLIP_TEXT_SEQ_DIM = 77
CLIP_TEXT_EMB_DIM = 1280
RETRIEVAL_SEQ_DIM = 257
RETRIEVAL_EMB_DIM = 1024
LATENT_EMB_DIM = 91168
GIT_SEQ_DIM = 257
GIT_EMB_DIM = 1024
TRAIN_TARGET_CHOICES = ["all", "image", "text", "prompt", "blurry", "retrieval"]
TOPDOWN_SOURCE_CHOICES = ["none", "all", "only_early", "only_mid", "only_high", "only_mid_high", "only_non_early"]


class VoxelMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, num_layers=2, dropout=0.0):
        super().__init__()
        if num_layers < 2:
            raise ValueError("mlp_num_layers must be at least 2.")

        layers = [nn.LayerNorm(input_dim)]
        in_dim = input_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ROIHierarchyGNN(nn.Module):
    def __init__(self, early_dim, mid_dim, high_dim, output_dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.early_proj = nn.Linear(early_dim, hidden_dim)
        self.mid_proj = nn.Linear(mid_dim, hidden_dim)
        self.high_proj = nn.Linear(high_dim, hidden_dim)

        self.bu_e_to_m = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.bu_m_to_h = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.td_h_to_m = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.td_m_to_e = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.bu_mid_norm = nn.LayerNorm(hidden_dim)
        self.bu_high_norm = nn.LayerNorm(hidden_dim)
        self.td_mid_norm = nn.LayerNorm(hidden_dim)
        self.td_early_norm = nn.LayerNorm(hidden_dim)
        self.fuse_norm = nn.LayerNorm(hidden_dim * 4)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.out = nn.Linear(hidden_dim * 4, output_dim)

    def forward(self, early_x, mid_x, high_x):
        early_h = self.early_proj(early_x)
        mid_h = self.mid_proj(mid_x)
        high_h = self.high_proj(high_x)

        bu_mid = self.bu_mid_norm(torch.nn.functional.gelu(mid_h + self.bu_e_to_m(early_h)))
        bu_high = self.bu_high_norm(torch.nn.functional.gelu(high_h + self.bu_m_to_h(bu_mid)))

        td_mid = self.td_mid_norm(torch.nn.functional.gelu(mid_h + self.td_h_to_m(high_h)))
        td_early = self.td_early_norm(torch.nn.functional.gelu(early_h + self.td_m_to_e(td_mid)))

        fused = torch.cat([bu_high, high_h, td_mid, td_early], dim=1)
        fused = self.dropout(self.fuse_norm(fused))
        return self.out(fused)


class ROIJointGateMLP(nn.Module):
    def __init__(self, early_dim, mid_dim, high_dim, output_dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.early_proj = nn.Linear(early_dim, hidden_dim)
        self.mid_proj = nn.Linear(mid_dim, hidden_dim)
        self.high_proj = nn.Linear(high_dim, hidden_dim)
        self.gate_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dim, 3),
        )
        self.decoder = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, early_x, mid_x, high_x, gate_temperature=1.0, gate_min=0.5, gate_max=1.5):
        early_h = torch.nn.functional.gelu(self.early_proj(early_x))
        mid_h = torch.nn.functional.gelu(self.mid_proj(mid_x))
        high_h = torch.nn.functional.gelu(self.high_proj(high_x))
        gate_logits = self.gate_head(torch.cat([early_h, mid_h, high_h], dim=1))
        gate_probs = torch.softmax(gate_logits / max(float(gate_temperature), 1e-6), dim=1)
        gates = gate_min + (gate_max - gate_min) * gate_probs * 3.0
        gated = torch.cat(
            [
                early_h * gates[:, 0:1],
                mid_h * gates[:, 1:2],
                high_h * gates[:, 2:3],
            ],
            dim=1,
        )
        return self.decoder(gated), gates


def parse_args():
    parser = argparse.ArgumentParser(description="Unified Wallbreaker train / test / eval pipeline")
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
    parser.add_argument("--gap_softening_strength", type=float, default=0.35, help="Maximum interpolation weight for uncertainty-aware target softening.")
    parser.add_argument("--gap_softening_text_weight", type=float, default=0.25, help="Target-specific multiplier for text softening.")
    parser.add_argument("--gap_softening_image_weight", type=float, default=1.0, help="Target-specific multiplier for image softening.")
    parser.add_argument("--gap_softening_blurry_weight", type=float, default=0.75, help="Target-specific multiplier for blurry softening.")
    parser.add_argument("--gap_softening_prompt_weight", type=float, default=0.30, help="Target-specific multiplier for prompt softening.")
    parser.add_argument("--gap_softening_retrieval_weight", type=float, default=0.35, help="Target-specific multiplier for retrieval softening.")
    parser.add_argument("--gap_uncertainty_text_weight", type=float, default=0.4, help="Weight of text prediction error in the gap proxy.")
    parser.add_argument("--gap_uncertainty_image_weight", type=float, default=0.4, help="Weight of image prediction error in the gap proxy.")
    parser.add_argument("--gap_uncertainty_blurry_weight", type=float, default=0.2, help="Weight of blurry prediction error in the gap proxy.")
    parser.add_argument(
        "--use_dual_path_conditioner",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply a trained dual-path conditioner to the predicted text/image/blurry heads before diffusion inference.",
    )
    parser.add_argument(
        "--dual_path_checkpoint",
        type=str,
        default=None,
        help="Path to a trained dual-path conditioner checkpoint.",
    )
    parser.add_argument(
        "--use_block_dual_path_adapter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply trained block-level dual-path adapters inside Stage C and Stage B during diffusion inference.",
    )
    parser.add_argument(
        "--block_dual_path_checkpoint",
        type=str,
        default=None,
        help="Path to a trained block-level dual-path adapter checkpoint.",
    )
    parser.add_argument(
        "--use_generation_gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use a trained ROI gate predictor to derive sample-wise semantic and structure controls during reconstruction.",
    )
    parser.add_argument(
        "--generation_gate_checkpoint",
        type=str,
        default=None,
        help="Checkpoint name whose roi_gate_state.pkl should be used for generation-time gate prediction.",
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
    parser.add_argument(
        "--twopass_semantic_structure",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Inference-only two-pass reconstruction: both passes use blurry as the structure anchor, with a more top-down first pass and a more bottom-up second pass.",
    )
    parser.add_argument(
        "--twopass_td_textstrength",
        type=float,
        default=0.7,
        help="Text guidance strength for the first-pass top-down semantic pass.",
    )
    parser.add_argument(
        "--twopass_td_strength",
        type=float,
        default=0.55,
        help="Img2img strength for the first-pass top-down semantic pass, still using blurry as the init image.",
    )
    parser.add_argument(
        "--twopass_bu_textstrength",
        type=float,
        default=0.25,
        help="Text guidance strength for the bottom-up structure refinement pass.",
    )
    parser.add_argument(
        "--twopass_bu_strength",
        type=float,
        default=0.35,
        help="Img2img strength for the bottom-up structure refinement pass.",
    )
    parser.add_argument(
        "--twopass_blur_mix",
        type=float,
        default=0.3,
        help="Blend weight for the blurry low-level image when building the second-pass init image.",
    )
    parser.add_argument(
        "--adaptive_tradeoff_inference",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Inference-only adaptive tradeoff: generate semantic-heavy, balanced, and blurry-heavy candidates and pick the best one per sample.",
    )
    parser.add_argument(
        "--adaptive_sem_textstrength",
        type=float,
        default=0.85,
        help="Text guidance strength for the semantic-heavy candidate branch.",
    )
    parser.add_argument(
        "--adaptive_sem_strength",
        type=float,
        default=0.45,
        help="Img2img strength for the semantic-heavy candidate branch.",
    )
    parser.add_argument(
        "--adaptive_bal_textstrength",
        type=float,
        default=0.65,
        help="Text guidance strength for the balanced candidate branch.",
    )
    parser.add_argument(
        "--adaptive_bal_strength",
        type=float,
        default=0.5,
        help="Img2img strength for the balanced candidate branch.",
    )
    parser.add_argument(
        "--adaptive_blu_textstrength",
        type=float,
        default=0.4,
        help="Text guidance strength for the blurry-heavy candidate branch.",
    )
    parser.add_argument(
        "--adaptive_blu_strength",
        type=float,
        default=0.6,
        help="Img2img strength for the blurry-heavy candidate branch.",
    )
    parser.add_argument(
        "--train_targets",
        nargs="+",
        default=["all"],
        choices=TRAIN_TARGET_CHOICES,
        help="Which trainable targets to fit during the train stage.",
    )
    parser.add_argument(
        "--semantic_first_target",
        type=str,
        default="none",
        choices=["none", "text", "prompt", "retrieval"],
        help="Optional semantic target to predict first and concatenate back into the decoder input.",
    )
    parser.add_argument(
        "--semantic_first_downstream_targets",
        nargs="+",
        default=["image", "blurry"],
        choices=TRAIN_TARGET_CHOICES[1:],
        help="Targets that should consume the semantic-first augmented input.",
    )
    parser.add_argument(
        "--semantic_first_reduce",
        type=str,
        default="mean",
        choices=["mean", "flatten"],
        help="How to reduce the semantic prediction before concatenating it back into the decoder input.",
    )
    parser.add_argument(
        "--topdown_residual_source_strategy",
        type=str,
        default="none",
        choices=TOPDOWN_SOURCE_CHOICES,
        help="Optional ROI source used to build a coarse top-down decoder before residual refinement.",
    )
    parser.add_argument(
        "--topdown_residual_downstream_targets",
        nargs="+",
        default=["image", "blurry"],
        choices=TRAIN_TARGET_CHOICES[1:],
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
        choices=TOPDOWN_SOURCE_CHOICES,
        help="Optional ROI source used to build the semantic late-fusion branch.",
    )
    parser.add_argument(
        "--late_fusion_downstream_targets",
        nargs="+",
        default=["image"],
        choices=TRAIN_TARGET_CHOICES[1:],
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
        choices=TOPDOWN_SOURCE_CHOICES,
        help="ROI source used for the bottom-up image branch.",
    )
    parser.add_argument(
        "--bipath_td_source_strategy",
        type=str,
        default="only_high",
        choices=TOPDOWN_SOURCE_CHOICES,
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
        help="Enable iterative text+image refinement with bottom-up and top-down ridge updates.",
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
        help="How to reduce intermediate iterative-refinement predictions before feeding the next stage.",
    )
    parser.add_argument(
        "--iterrefine_text_alpha",
        type=float,
        default=0.2,
        help="Bottom-up fusion weight for the refined text head. Top-down uses 1-alpha.",
    )
    parser.add_argument(
        "--iterrefine_image_alpha",
        type=float,
        default=0.6,
        help="Bottom-up fusion weight for the refined image head. Top-down uses 1-alpha.",
    )
    parser.add_argument(
        "--iterrefine_blurry_alpha",
        type=float,
        default=0.9,
        help="Bottom-up fusion weight for the refined blurry head. Top-down uses 1-alpha.",
    )
    parser.add_argument(
        "--iterrefine_text_noise_std",
        type=float,
        default=0.01,
        help="Structured latent noise std used for the text head during iterative refinement training.",
    )
    parser.add_argument(
        "--iterrefine_image_noise_std",
        type=float,
        default=0.03,
        help="Structured latent noise std used for the image head during iterative refinement training.",
    )
    parser.add_argument(
        "--iterrefine_blurry_noise_std",
        type=float,
        default=0.01,
        help="Structured latent noise std used for the blurry head during iterative refinement training.",
    )
    parser.add_argument(
        "--iterrefine_noise_inference_scale",
        type=float,
        default=0.0,
        help="Optional scaling applied to structured latent noise during iterative-refinement inference. Default 0 keeps evaluation deterministic.",
    )
    return parser.parse_args()


def resolve_paths(args):
    src_root = Path(__file__).resolve().parent
    project_root = src_root.parent.parent
    args.checkpoint_name = args.checkpoint_name or args.model_name
    args.imagery_data_path = args.imagery_data_path or args.data_path
    args.embedding_data_path = args.embedding_data_path or args.imagery_data_path
    args.train_log_dir = project_root / "train_logs" / args.checkpoint_name
    args.eval_dir = project_root / "evals" / args.model_name
    args.tables_dir = project_root / "tables"
    args.raw_path = args.raw_path if args.raw_path not in (None, "", "raw_outputs") else str(project_root / "raw_outputs")
    args.train_log_dir.mkdir(parents=True, exist_ok=True)
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    return args


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_train_images_and_captions(args):
    x_train, valid_nsd_ids_train, _, _ = utils.load_nsd(
        subject=args.subj,
        num_sessions=args.num_sessions,
        data_path=args.data_path,
    )
    with h5py.File(f"{args.data_path}/coco_images_224_float16.hdf5", "r") as f:
        images = f["images"]
        captions = load_train_captions(args)
        train_images = torch.zeros((len(valid_nsd_ids_train), 3, 224, 224))
        train_captions = np.zeros((len(valid_nsd_ids_train),), dtype=object)
        for i, idx in enumerate(valid_nsd_ids_train):
            train_images[i] = torch.from_numpy(images[idx])
            train_captions[i] = captions[idx]
    return x_train, valid_nsd_ids_train, train_images, train_captions


def build_gap_source_args(args, checkpoint_name):
    source_args = copy.deepcopy(args)
    source_args.model_name = checkpoint_name
    source_args.checkpoint_name = checkpoint_name
    source_args.use_dual_path_conditioner = False
    source_args.dual_path_checkpoint = None
    source_args.use_block_dual_path_adapter = False
    source_args.block_dual_path_checkpoint = None
    return resolve_paths(source_args)


def _normalize_sample_score(score):
    score = score.to(torch.float32)
    score = score - score.min()
    denom = score.max().clamp_min(1e-6)
    return score / denom


def estimate_gap_uncertainty(args, x_train, targets, device):
    source_checkpoint = getattr(args, "gap_source_checkpoint", None) or args.checkpoint_name or args.model_name
    if not source_checkpoint:
        raise ValueError("--gap_soft_targets requires --gap_source_checkpoint or an existing checkpoint_name.")

    source_args = build_gap_source_args(args, source_checkpoint)
    required = {"text", "image", "blurry", "prompt", "retrieval"}
    available = required.intersection(targets.keys())
    if not available:
        raise ValueError("--gap_soft_targets requires at least one supported target in train_targets.")

    pred_outputs = {}
    for target_name in sorted(available):
        pred = predict_target_from_voxels(source_args, target_name, x_train, device)
        pred = maybe_apply_target_normalization(source_args, target_name, pred)
        pred_outputs[target_name] = pred.to(torch.float32).cpu()

    components = []
    if "text" in available:
        pred = pred_outputs["text"].mean(dim=1)
        gt = targets["text"]["tensor"].to(torch.float32).mean(dim=1)
        text_err = 1.0 - torch.nn.functional.cosine_similarity(pred, gt, dim=1)
        components.append(getattr(args, "gap_uncertainty_text_weight", 0.4) * _normalize_sample_score(text_err))
    if "image" in available:
        pred = pred_outputs["image"].flatten(1)
        gt = targets["image"]["tensor"].to(torch.float32).flatten(1)
        image_err = 1.0 - torch.nn.functional.cosine_similarity(pred, gt, dim=1)
        components.append(getattr(args, "gap_uncertainty_image_weight", 0.4) * _normalize_sample_score(image_err))
    if "blurry" in available:
        pred = torch.nn.functional.adaptive_avg_pool1d(pred_outputs["blurry"].unsqueeze(1), 256).squeeze(1)
        gt = torch.nn.functional.adaptive_avg_pool1d(targets["blurry"]["tensor"].to(torch.float32).unsqueeze(1), 256).squeeze(1)
        blurry_err = torch.mean((pred - gt) ** 2, dim=1)
        components.append(getattr(args, "gap_uncertainty_blurry_weight", 0.2) * _normalize_sample_score(blurry_err))
    if "prompt" in available:
        pred = pred_outputs["prompt"].mean(dim=1)
        gt = targets["prompt"]["tensor"].to(torch.float32).mean(dim=1)
        prompt_err = 1.0 - torch.nn.functional.cosine_similarity(pred, gt, dim=1)
        components.append(0.2 * _normalize_sample_score(prompt_err))
    if "retrieval" in available:
        pred = pred_outputs["retrieval"].mean(dim=1)
        gt = targets["retrieval"]["tensor"].to(torch.float32).mean(dim=1)
        retrieval_err = 1.0 - torch.nn.functional.cosine_similarity(pred, gt, dim=1)
        components.append(0.2 * _normalize_sample_score(retrieval_err))

    uncertainty = torch.stack(components, dim=0).sum(dim=0)
    uncertainty = _normalize_sample_score(uncertainty)
    return uncertainty, pred_outputs


def apply_gap_soft_targeting(args, targets, uncertainty, pred_outputs):
    soften_targets = set(getattr(args, "gap_soften_targets", ["image", "blurry", "prompt", "retrieval"]))
    base_alpha = uncertainty.clamp(0, 1) * float(getattr(args, "gap_softening_strength", 0.35))
    updated = dict(targets)
    for target_name in soften_targets:
        if target_name not in targets or target_name not in pred_outputs:
            continue
        target_tensor = targets[target_name]["tensor"].to(torch.float32)
        pred_tensor = pred_outputs[target_name].to(torch.float32)
        target_weight = float(getattr(args, f"gap_softening_{target_name}_weight", 1.0))
        alpha = (base_alpha * target_weight).clamp(0, 1)
        view_shape = [alpha.shape[0]] + [1] * (target_tensor.ndim - 1)
        softened = (1.0 - alpha.view(*view_shape)) * target_tensor + alpha.view(*view_shape) * pred_tensor
        target_entry = dict(targets[target_name])
        target_entry["tensor"] = softened
        updated[target_name] = target_entry
    return updated


def load_dual_path_conditioner_for_inference(args, device):
    if not getattr(args, "use_dual_path_conditioner", False):
        return None
    if not args.dual_path_checkpoint:
        raise ValueError("--use_dual_path_conditioner requires --dual_path_checkpoint.")
    checkpoint = torch.load(args.dual_path_checkpoint, map_location=device)
    model = build_dual_path_conditioner(
        hidden_dim=checkpoint.get("hidden_dim", 1024),
        dropout=checkpoint.get("dropout", 0.1),
        blurry_dim=checkpoint.get("blurry_dim", LATENT_EMB_DIM),
        blurry_pool_bins=checkpoint.get("blurry_pool_bins", 256),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def apply_dual_path_conditioner(pred_outputs, conditioner, device):
    if conditioner is None:
        return pred_outputs
    required = {"text", "image", "blurry"}
    if not required.issubset(pred_outputs.keys()):
        missing = ", ".join(sorted(required - set(pred_outputs.keys())))
        raise ValueError(f"Dual-path conditioner requires predicted targets: {missing}")
    with torch.no_grad():
        adapted = conditioner(
            pred_outputs["text"].to(device).to(torch.float32),
            pred_outputs["image"].to(device).to(torch.float32),
            pred_outputs["blurry"].to(device).to(torch.float32),
        )
    updated = dict(pred_outputs)
    for key, value in adapted.items():
        updated[key] = value.detach().cpu()
    return updated


def load_block_dual_path_adapters_for_inference(args, device):
    if not getattr(args, "use_block_dual_path_adapter", False):
        return None, None
    if not args.block_dual_path_checkpoint:
        raise ValueError("--use_block_dual_path_adapter requires --block_dual_path_checkpoint.")
    checkpoint = torch.load(args.block_dual_path_checkpoint, map_location=device)
    from sc_reconstructor import build_stage_b_dual_path_adapter, build_stage_c_dual_path_adapter

    stage_c = build_stage_c_dual_path_adapter(device=device)
    stage_b = build_stage_b_dual_path_adapter(device=device)
    stage_c.load_state_dict(checkpoint["stage_c_state_dict"])
    stage_b.load_state_dict(checkpoint["stage_b_state_dict"])
    stage_c.eval()
    stage_b.eval()
    return stage_c, stage_b


def _clamp01(value):
    return float(np.clip(value, 0.0, 1.0))


def _normalize_interval(value, lo, hi):
    value = np.asarray(value, dtype=np.float32)
    lo = float(lo)
    hi = float(hi)
    if hi - lo < 1e-8:
        return np.zeros_like(value, dtype=np.float32)
    return np.clip((value - lo) / (hi - lo), 0.0, 1.0).astype(np.float32, copy=False)


def _map_signed_simplex_score(simplex_weights, coeffs):
    coeffs = np.asarray(coeffs, dtype=np.float32)
    weights = np.stack(
        [
            np.asarray(simplex_weights["early"], dtype=np.float32),
            np.asarray(simplex_weights["mid"], dtype=np.float32),
            np.asarray(simplex_weights["high"], dtype=np.float32),
        ],
        axis=1,
    )
    raw = weights @ coeffs
    lo = float(np.min(coeffs))
    hi = float(np.max(coeffs))
    if hi - lo < 1e-8:
        return np.zeros(len(weights), dtype=np.float32)
    return np.clip((raw - lo) / (hi - lo), 0.0, 1.0).astype(np.float32, copy=False)


def _interpolate_control(min_value, max_value, alpha):
    alpha = np.asarray(alpha, dtype=np.float32)
    return (float(min_value) + (float(max_value) - float(min_value)) * alpha).astype(np.float32, copy=False)


def _compute_gate_policy_alpha(args, gate_probs):
    high = np.asarray(gate_probs["high"], dtype=np.float32)
    early = np.asarray(gate_probs["early"], dtype=np.float32)
    if getattr(args, "gate_policy_alpha_source", "high_minus_early") == "high":
        raw = high
    else:
        raw = high - early
    return _normalize_interval(raw, float(args.gate_policy_alpha_low), float(args.gate_policy_alpha_high))


def compute_generation_controls_from_gate_probs(args, gate_probs):
    semantic_drive = _map_signed_simplex_score(
        gate_probs,
        [
            -float(args.gate_semantic_early_weight),
            float(args.gate_semantic_mid_weight),
            float(args.gate_semantic_high_weight),
        ],
    )
    structure_anchor = _map_signed_simplex_score(
        gate_probs,
        [
            float(args.gate_structure_early_weight),
            float(args.gate_structure_mid_weight),
            -float(args.gate_structure_high_weight),
        ],
    )
    mid = np.asarray(gate_probs["mid"], dtype=np.float32)
    image_drive = np.clip(semantic_drive + float(args.gate_mid_image_bonus) * (mid - (1.0 / 3.0)), 0.0, 1.0).astype(np.float32, copy=False)
    policy_alpha = _compute_gate_policy_alpha(args, gate_probs)
    if getattr(args, "use_gate_policy_interpolation", False):
        return {
            "semantic_drive": semantic_drive,
            "structure_anchor": structure_anchor,
            "policy_alpha": policy_alpha,
            "text_strength": _interpolate_control(args.gate_policy_text_base, args.gate_policy_text_sem, policy_alpha),
            "image_strength": _interpolate_control(args.gate_policy_image_base, args.gate_policy_image_sem, policy_alpha),
            "stage_c_strength": _interpolate_control(args.gate_policy_stage_c_base, args.gate_policy_stage_c_sem, policy_alpha),
            "structure_strength": _interpolate_control(args.gate_policy_structure_base, args.gate_policy_structure_sem, policy_alpha),
        }
    return {
        "semantic_drive": semantic_drive,
        "structure_anchor": structure_anchor,
        "policy_alpha": policy_alpha,
        "text_strength": _interpolate_control(args.gate_min_text_strength, args.gate_max_text_strength, semantic_drive),
        "image_strength": _interpolate_control(args.gate_min_image_strength, args.gate_max_image_strength, image_drive),
        "stage_c_strength": _interpolate_control(args.gate_min_stage_c_strength, args.gate_max_stage_c_strength, semantic_drive),
        "structure_strength": _interpolate_control(args.gate_min_structure_strength, args.gate_max_structure_strength, structure_anchor),
    }


def get_generation_controls_for_index(args, idx):
    controls = getattr(args, "generation_controls", None)
    gates = getattr(args, "generation_gate_scores", None)
    if controls is None or gates is None:
        return None
    return {
        "early": float(gates["early"][idx]),
        "mid": float(gates["mid"][idx]),
        "high": float(gates["high"][idx]),
        "semantic_drive": float(controls["semantic_drive"][idx]),
        "structure_anchor": float(controls["structure_anchor"][idx]),
        "policy_alpha": float(controls["policy_alpha"][idx]),
        "text_strength": float(controls["text_strength"][idx]),
        "image_strength": float(controls["image_strength"][idx]),
        "stage_c_strength": float(controls["stage_c_strength"][idx]),
        "structure_strength": float(controls["structure_strength"][idx]),
    }


def format_generation_gate_summary(control_entry):
    if control_entry is None:
        return None
    return (
        "generation gate summary\n"
        f"early\t{control_entry['early']:.6f}\n"
        f"mid\t{control_entry['mid']:.6f}\n"
        f"high\t{control_entry['high']:.6f}\n"
        f"semantic_drive\t{control_entry['semantic_drive']:.6f}\n"
        f"structure_anchor\t{control_entry['structure_anchor']:.6f}\n"
        f"policy_alpha\t{control_entry['policy_alpha']:.6f}\n"
        f"text_strength\t{control_entry['text_strength']:.6f}\n"
        f"image_strength\t{control_entry['image_strength']:.6f}\n"
        f"stage_c_strength\t{control_entry['stage_c_strength']:.6f}\n"
        f"structure_strength\t{control_entry['structure_strength']:.6f}\n"
    )


def get_inference_output_paths(args):
    paths = {
        "recons": args.eval_dir / f"{args.model_name}_all_recons_{args.mode}.pt",
    }
    if args.blurry_recon:
        paths["blurry_recons"] = args.eval_dir / f"{args.model_name}_all_blurryrecons_{args.mode}.pt"
    if args.prompt_recon:
        paths["pred_captions"] = args.eval_dir / f"{args.model_name}_all_predcaptions_{args.mode}.pt"
    return paths


def get_evaluation_output_paths(args):
    paths = {}
    if args.criteria in {"all", "image"}:
        paths["image_metrics"] = args.tables_dir / f"{args.model_name}_all_recons_{args.mode}.csv"
        paths["image_metrics_avg"] = args.tables_dir / f"{args.model_name}_all_recons_{args.mode}_avg.csv"
    if args.criteria in {"all", "caption"}:
        paths["caption_metrics"] = args.tables_dir / f"{args.model_name}_all_recons_{args.mode}_caption_metrics.csv"
    return paths


def maybe_skip_inference(args):
    if args.force:
        return False
    output_paths = get_inference_output_paths(args)
    if all(path.exists() for path in output_paths.values()):
        formatted = ", ".join(f"{name}={path}" for name, path in output_paths.items())
        print(f"Inference outputs already exist; skipping test stage. Use --force to rerun. ({formatted})")
        return True
    return False


def maybe_skip_evaluation(args):
    if args.force:
        return False
    output_paths = get_evaluation_output_paths(args)
    if output_paths and all(path.exists() for path in output_paths.values()):
        formatted = ", ".join(f"{name}={path}" for name, path in output_paths.items())
        print(f"Evaluation outputs already exist; skipping eval stage. Use --force to rerun. ({formatted})")
        return True
    return False


def get_text_embedding_variant(caption_type):
    variant = TEXT_EMBEDDING_VARIANT
    if caption_type != "coco":
        variant += f"_{caption_type}"
    return variant


def get_target_weight_path(args, target_name):
    suffix = args.encoder_type if args.encoder_type in {"ridge", "rrr", "roi_gnn"} else "mlp"
    ext = "pkl" if args.encoder_type in {"ridge", "rrr"} else "pt"
    return args.train_log_dir / f"{suffix}_{target_name}_weights.{ext}"


def get_aux_target_weight_path(args, target_name, aux_name):
    suffix = args.encoder_type if args.encoder_type in {"ridge", "rrr", "roi_gnn"} else "mlp"
    ext = "pkl" if args.encoder_type in {"ridge", "rrr"} else "pt"
    return args.train_log_dir / f"{suffix}_{target_name}_{aux_name}_weights.{ext}"


def get_suffix(args):
    num_sessions = float(args.num_sessions)
    if num_sessions.is_integer():
        return f"{int(num_sessions)}sess"
    return f"{num_sessions}sess"


def get_train_embedding_dir(args):
    return Path(args.embedding_data_path) / "preprocessed_data" / f"subject{args.subj}"


def get_enabled_target_names(args):
    target_names = {"image"}
    if args.dual_guidance:
        target_names.add("text")
    if args.prompt_recon:
        target_names.add("prompt")
    if args.blurry_recon:
        target_names.add("blurry")
    if args.retrieval:
        target_names.add("retrieval")
    return target_names


def get_requested_train_targets(args):
    requested = set(args.train_targets)
    if "all" in requested:
        return get_enabled_target_names(args)

    enabled = get_enabled_target_names(args)
    selected = requested & enabled
    skipped = sorted(requested - enabled)
    if skipped:
        print(
            "Skipping requested train targets disabled by current feature flags: "
            + ", ".join(skipped)
        )
    if not selected:
        raise ValueError(
            "No valid train targets selected. "
            "Enable the corresponding feature flags or use --train_targets all."
        )
    return selected


def is_semantic_first_enabled(args):
    return getattr(args, "semantic_first_target", "none") != "none"


def get_semantic_first_downstream_targets(args):
    if not is_semantic_first_enabled(args):
        return set()
    downstream = set(getattr(args, "semantic_first_downstream_targets", []))
    downstream.discard(args.semantic_first_target)
    return downstream


def is_topdown_residual_enabled(args):
    return getattr(args, "topdown_residual_source_strategy", "none") != "none"


def get_topdown_residual_downstream_targets(args):
    if not is_topdown_residual_enabled(args):
        return set()
    return set(getattr(args, "topdown_residual_downstream_targets", []))


def is_late_fusion_enabled(args):
    return getattr(args, "late_fusion_source_strategy", "none") != "none"


def get_late_fusion_downstream_targets(args):
    if not is_late_fusion_enabled(args):
        return set()
    return set(getattr(args, "late_fusion_downstream_targets", []))


def is_bipath_enabled(args):
    return bool(getattr(args, "bipath_hierarchical", False))


def is_iterrefine_enabled(args):
    return bool(getattr(args, "iterrefine_text_image", False))


def get_iterrefine_targets(args):
    raw_targets = getattr(args, "iterrefine_targets", ["text", "image", "blurry"])
    ordered = []
    seen = set()
    for target_name in raw_targets:
        if target_name not in seen:
            ordered.append(target_name)
            seen.add(target_name)
    return ordered


def get_target_prediction_spec(target_name):
    if target_name == "image":
        return (CLIP_SEQ_DIM, CLIP_EMB_DIM), False
    if target_name == "text":
        return (CLIP_TEXT_SEQ_DIM, CLIP_TEXT_EMB_DIM), False
    if target_name == "prompt":
        return (GIT_SEQ_DIM, GIT_EMB_DIM), False
    if target_name == "blurry":
        return (LATENT_EMB_DIM,), False
    if target_name == "retrieval":
        return (RETRIEVAL_SEQ_DIM, RETRIEVAL_EMB_DIM), True
    raise ValueError(f"Unsupported target_name: {target_name}")


def flatten_feature_tensor(x):
    if isinstance(x, torch.Tensor):
        return x.reshape(len(x), -1)
    x_np = np.asarray(x)
    return x_np.reshape(len(x_np), -1)


def concatenate_feature_inputs(x, semantic_pred):
    x_flat = flatten_feature_tensor(x)
    semantic_flat = flatten_feature_tensor(semantic_pred)
    if isinstance(x_flat, torch.Tensor):
        semantic_flat = torch.as_tensor(semantic_flat, dtype=x_flat.dtype, device=x_flat.device)
        return torch.cat([x_flat, semantic_flat], dim=1)
    semantic_np = np.asarray(semantic_flat, dtype=np.float32)
    return np.concatenate([np.asarray(x_flat, dtype=np.float32), semantic_np], axis=1)


def reduce_semantic_prediction(semantic_pred, reduce_mode):
    if reduce_mode == "flatten":
        return semantic_pred
    if reduce_mode != "mean":
        raise ValueError(f"Unsupported semantic_first_reduce: {reduce_mode}")

    if isinstance(semantic_pred, torch.Tensor):
        if semantic_pred.ndim <= 2:
            return semantic_pred
        return semantic_pred.mean(dim=1)

    semantic_np = np.asarray(semantic_pred)
    if semantic_np.ndim <= 2:
        return semantic_np
    return semantic_np.mean(axis=1)


def normalize_pred_for_target(pred, target_name, norm_targets):
    if target_name == "prompt":
        return normalize_prompt_prediction(pred, norm_targets[target_name])
    pred = normalize_prediction(pred, norm_targets[target_name])
    if target_name == "retrieval":
        pred = torch.nn.functional.normalize(pred, p=2, dim=2)
    return pred


def maybe_apply_semantic_normalization(args, semantic_target_name, pred):
    return maybe_apply_target_normalization(args, semantic_target_name, pred)


def maybe_apply_target_normalization(args, target_name, pred):
    if args.encoder_type not in {"ridge", "rrr"} or not args.normalize_preds:
        return pred
    norm_targets = load_normalization_targets(args)
    if target_name not in norm_targets:
        return pred
    return normalize_pred_for_target(pred, target_name, norm_targets)


def predict_target_from_voxels(args, target_name, voxels_2d, device):
    shape, normalize_input = get_target_prediction_spec(target_name)
    return predict_with_saved_encoder(
        args,
        target_name,
        voxels_2d,
        shape,
        normalize_input=normalize_input,
        device=device,
    )


def fit_ridge_or_raise(args, x_train, target_tensor, weight_path, normalize_input, device):
    if args.encoder_type != "ridge":
        raise ValueError("bipath_hierarchical currently supports ridge only.")
    fit_ridge_chunked(
        x_train=x_train,
        target_tensor=target_tensor,
        weight_path=weight_path,
        alpha=args.weight_decay,
        chunk_size=args.ridge_chunk_size,
        normalize_input=normalize_input,
        backend=args.ridge_backend,
        device=device,
        torch_dtype_name=args.ridge_torch_dtype,
    )


def predict_saved_target(args, target_name, voxels, device, weight_path_override=None):
    shape, normalize_input = get_target_prediction_spec(target_name)
    return predict_with_saved_encoder(
        args,
        target_name,
        voxels,
        shape,
        normalize_input=normalize_input,
        device=device,
        weight_path_override=weight_path_override,
    )


def reduce_bipath_feature(args, target_name, pred):
    return reduce_semantic_prediction(
        maybe_apply_target_normalization(args, target_name, pred),
        args.bipath_reduce,
    )


def reduce_iterrefine_feature(args, target_name, pred):
    if target_name == "blurry":
        if isinstance(pred, torch.Tensor):
            if pred.ndim == 2:
                return pred.mean(dim=1, keepdim=True)
            if pred.ndim > 2:
                return pred.reshape(len(pred), -1).mean(dim=1, keepdim=True)
        pred_np = np.asarray(pred)
        if pred_np.ndim >= 2:
            return pred_np.reshape(len(pred_np), -1).mean(axis=1, keepdims=True)
    return reduce_semantic_prediction(
        maybe_apply_target_normalization(args, target_name, pred),
        args.iterrefine_reduce,
    )


def append_feature_if_present(base_features, extra_features):
    if extra_features is None:
        return base_features
    return concatenate_feature_inputs(base_features, extra_features)


def get_iterrefine_noise_std(args, target_name):
    if target_name == "text":
        return args.iterrefine_text_noise_std
    if target_name == "image":
        return args.iterrefine_image_noise_std
    if target_name == "blurry":
        return args.iterrefine_blurry_noise_std
    return 0.0


def maybe_add_iterrefine_noise(args, target_name, feature, training=True):
    std = get_iterrefine_noise_std(args, target_name)
    if not training:
        std = std * max(getattr(args, "iterrefine_noise_inference_scale", 0.0), 0.0)
    if std <= 0:
        return feature
    if isinstance(feature, torch.Tensor):
        return feature + torch.randn_like(feature) * std
    feature_np = np.asarray(feature, dtype=np.float32)
    noise = np.random.normal(loc=0.0, scale=std, size=feature_np.shape).astype(np.float32)
    return feature_np + noise


def train_bipath_image(args, image_cfg, targets, device):
    stage_inputs = getattr(args, "bipath_stage_train", None)
    if stage_inputs is None:
        raise ValueError("Missing bipath_stage_train inputs.")

    early = stage_inputs["early"]
    mid = stage_inputs["mid"]
    bu_final_source = stage_inputs["bu_final"]
    td_seed_source = stage_inputs["td_seed"]

    bu_stage1_weight = get_aux_target_weight_path(args, "image", "bipath_bu_stage1")
    bu_stage2_weight = get_aux_target_weight_path(args, "image", "bipath_bu_stage2")
    bu_final_weight = get_aux_target_weight_path(args, "image", "bupath")
    td_sem_weight = get_aux_target_weight_path(args, args.bipath_td_semantic_target, "bipath_td_semantic")
    td_stage2_weight = get_aux_target_weight_path(args, "image", "bipath_td_stage2")
    td_generator_weight = get_aux_target_weight_path(args, "image", "bipath_td_generator")
    td_correction_weight = get_aux_target_weight_path(args, "image", "bipath_td_correction")

    print(
        "Training bipath hierarchical ridge for image: "
        f"bu=early->mid->{args.bipath_bu_source_strategy}, "
        f"td={args.bipath_td_source_strategy}->{args.bipath_td_semantic_target}->mid + "
        f"{args.bipath_td_correction_scale:.3f}*early, "
        f"alpha={args.bipath_image_alpha:.3f}, beta={1.0 - args.bipath_image_alpha:.3f}"
    )

    fit_ridge_or_raise(args, early, image_cfg["tensor"], bu_stage1_weight, image_cfg["normalize_input"], device)
    bu_stage1_pred = predict_saved_target(args, "image", early, device, weight_path_override=bu_stage1_weight)
    bu_stage1_feat = reduce_bipath_feature(args, "image", bu_stage1_pred)

    bu_stage2_input = concatenate_feature_inputs(mid, bu_stage1_feat)
    fit_ridge_or_raise(args, bu_stage2_input, image_cfg["tensor"], bu_stage2_weight, image_cfg["normalize_input"], device)
    bu_stage2_pred = predict_saved_target(args, "image", bu_stage2_input, device, weight_path_override=bu_stage2_weight)
    bu_stage2_feat = reduce_bipath_feature(args, "image", bu_stage2_pred)

    bu_final_input = concatenate_feature_inputs(bu_final_source, bu_stage2_feat)
    fit_ridge_or_raise(args, bu_final_input, image_cfg["tensor"], bu_final_weight, image_cfg["normalize_input"], device)

    td_semantic_cfg = targets.get(args.bipath_td_semantic_target)
    if td_semantic_cfg is None:
        raise ValueError(
            f"bipath_td_semantic_target={args.bipath_td_semantic_target} is not enabled for this run. "
            "Enable the corresponding feature flag or change the semantic target."
        )
    fit_ridge_or_raise(
        args,
        td_seed_source,
        td_semantic_cfg["tensor"],
        td_sem_weight,
        td_semantic_cfg["normalize_input"],
        device,
    )
    td_semantic_pred = predict_saved_target(
        args,
        args.bipath_td_semantic_target,
        td_seed_source,
        device,
        weight_path_override=td_sem_weight,
    )
    td_semantic_feat = reduce_bipath_feature(args, args.bipath_td_semantic_target, td_semantic_pred)

    td_stage2_input = concatenate_feature_inputs(mid, td_semantic_feat)
    fit_ridge_or_raise(args, td_stage2_input, image_cfg["tensor"], td_stage2_weight, image_cfg["normalize_input"], device)
    td_stage2_pred = predict_saved_target(args, "image", td_stage2_input, device, weight_path_override=td_stage2_weight)
    td_stage2_feat = reduce_bipath_feature(args, "image", td_stage2_pred)
    fit_ridge_or_raise(args, td_stage2_feat, image_cfg["tensor"], td_generator_weight, image_cfg["normalize_input"], device)
    fit_ridge_or_raise(args, early, image_cfg["tensor"], td_correction_weight, image_cfg["normalize_input"], device)


def predict_bipath_image(args, device):
    stage_inputs = getattr(args, "bipath_stage_infer", None)
    if stage_inputs is None:
        raise ValueError("Missing bipath_stage_infer inputs.")

    early = stage_inputs["early"]
    mid = stage_inputs["mid"]
    bu_final_source = stage_inputs["bu_final"]
    td_seed_source = stage_inputs["td_seed"]

    bu_stage1_weight = get_aux_target_weight_path(args, "image", "bipath_bu_stage1")
    bu_stage2_weight = get_aux_target_weight_path(args, "image", "bipath_bu_stage2")
    bu_final_weight = get_aux_target_weight_path(args, "image", "bupath")
    td_sem_weight = get_aux_target_weight_path(args, args.bipath_td_semantic_target, "bipath_td_semantic")
    td_stage2_weight = get_aux_target_weight_path(args, "image", "bipath_td_stage2")
    td_generator_weight = get_aux_target_weight_path(args, "image", "bipath_td_generator")
    td_correction_weight = get_aux_target_weight_path(args, "image", "bipath_td_correction")

    bu_stage1_pred = predict_saved_target(args, "image", early, device, weight_path_override=bu_stage1_weight)
    bu_stage1_feat = reduce_bipath_feature(args, "image", bu_stage1_pred)
    bu_stage2_input = concatenate_feature_inputs(mid, bu_stage1_feat)
    bu_stage2_pred = predict_saved_target(args, "image", bu_stage2_input, device, weight_path_override=bu_stage2_weight)
    bu_stage2_feat = reduce_bipath_feature(args, "image", bu_stage2_pred)
    bu_final_input = concatenate_feature_inputs(bu_final_source, bu_stage2_feat)
    image_bu = predict_saved_target(args, "image", bu_final_input, device, weight_path_override=bu_final_weight)

    td_semantic_pred = predict_saved_target(
        args,
        args.bipath_td_semantic_target,
        td_seed_source,
        device,
        weight_path_override=td_sem_weight,
    )
    td_semantic_feat = reduce_bipath_feature(args, args.bipath_td_semantic_target, td_semantic_pred)
    td_stage2_input = concatenate_feature_inputs(mid, td_semantic_feat)
    td_stage2_pred = predict_saved_target(args, "image", td_stage2_input, device, weight_path_override=td_stage2_weight)
    td_stage2_feat = reduce_bipath_feature(args, "image", td_stage2_pred)
    image_td_generator = predict_saved_target(args, "image", td_stage2_feat, device, weight_path_override=td_generator_weight)
    image_td_correction = predict_saved_target(args, "image", early, device, weight_path_override=td_correction_weight)
    image_td = image_td_generator + args.bipath_td_correction_scale * image_td_correction

    print(
        "Bi-path hierarchical image fusion enabled: "
        f"bu=early->mid->{args.bipath_bu_source_strategy}, "
        f"td={args.bipath_td_source_strategy}->{args.bipath_td_semantic_target}->mid + "
        f"{args.bipath_td_correction_scale}*early, "
        f"alpha={args.bipath_image_alpha}, beta={1.0 - args.bipath_image_alpha}"
    )
    return args.bipath_image_alpha * image_bu + (1.0 - args.bipath_image_alpha) * image_td


def train_iterrefine_target(args, target_name, target_cfg, targets, device):
    stage_inputs = getattr(args, "iterrefine_stage_train", None)
    if stage_inputs is None:
        raise ValueError("Missing iterrefine_stage_train inputs.")

    early = stage_inputs["early"]
    mid = stage_inputs["mid"]
    high = stage_inputs["high"]

    bu_stage1_weight = get_aux_target_weight_path(args, target_name, "iterrefine_bu_stage1")
    bu_stage2_weight = get_aux_target_weight_path(args, target_name, "iterrefine_bu_stage2")
    bu_final_weight = get_aux_target_weight_path(args, target_name, "iterrefine_bupath")
    td_seed_weight = get_aux_target_weight_path(args, "text", "iterrefine_td_seed")
    blurry_seed_weight = get_aux_target_weight_path(args, "blurry", "iterrefine_bu_seed")
    td_stage2_weight = get_aux_target_weight_path(args, target_name, "iterrefine_td_stage2")
    td_final_weight = get_aux_target_weight_path(args, target_name, "iterrefine_tdpath")

    td_text_cfg = targets.get("text")
    if td_text_cfg is None:
        raise ValueError("iterrefine_text_image requires text training to be enabled.")
    iterrefine_targets = set(get_iterrefine_targets(args))
    blurry_cfg = targets.get("blurry") if "blurry" in iterrefine_targets else None

    if args.force or not td_seed_weight.exists():
        print("Training iterative-refinement top-down text seed from high ROI...")
        fit_ridge_or_raise(
            args,
            high,
            td_text_cfg["tensor"],
            td_seed_weight,
            td_text_cfg["normalize_input"],
            device,
        )
    blurry_seed_feat = None
    if blurry_cfg is not None:
        if args.force or not blurry_seed_weight.exists():
            print("Training iterative-refinement bottom-up blurry seed from early ROI...")
            fit_ridge_or_raise(
                args,
                early,
                blurry_cfg["tensor"],
                blurry_seed_weight,
                blurry_cfg["normalize_input"],
                device,
            )
        blurry_seed_pred = predict_saved_target(
            args,
            "blurry",
            early,
            device,
            weight_path_override=blurry_seed_weight,
        )
        blurry_seed_feat = reduce_iterrefine_feature(args, "blurry", blurry_seed_pred)

    fit_ridge_or_raise(args, early, target_cfg["tensor"], bu_stage1_weight, target_cfg["normalize_input"], device)
    bu_stage1_pred = predict_saved_target(args, target_name, early, device, weight_path_override=bu_stage1_weight)
    bu_stage1_feat = reduce_iterrefine_feature(args, target_name, bu_stage1_pred)
    bu_stage1_feat = maybe_add_iterrefine_noise(args, target_name, bu_stage1_feat, training=True)

    bu_stage2_input = concatenate_feature_inputs(mid, bu_stage1_feat)
    bu_stage2_input = append_feature_if_present(bu_stage2_input, blurry_seed_feat)
    fit_ridge_or_raise(args, bu_stage2_input, target_cfg["tensor"], bu_stage2_weight, target_cfg["normalize_input"], device)
    bu_stage2_pred = predict_saved_target(args, target_name, bu_stage2_input, device, weight_path_override=bu_stage2_weight)
    bu_stage2_feat = reduce_iterrefine_feature(args, target_name, bu_stage2_pred)
    bu_stage2_feat = maybe_add_iterrefine_noise(args, target_name, bu_stage2_feat, training=True)

    bu_final_input = concatenate_feature_inputs(high, bu_stage2_feat)
    td_seed_pred = predict_saved_target(args, "text", high, device, weight_path_override=td_seed_weight)
    td_seed_feat = reduce_iterrefine_feature(args, "text", td_seed_pred)
    td_seed_feat = maybe_add_iterrefine_noise(args, "text", td_seed_feat, training=True)
    bu_final_input = append_feature_if_present(bu_final_input, td_seed_feat)
    bu_final_input = append_feature_if_present(bu_final_input, blurry_seed_feat)
    fit_ridge_or_raise(args, bu_final_input, target_cfg["tensor"], bu_final_weight, target_cfg["normalize_input"], device)

    td_stage2_input = concatenate_feature_inputs(mid, td_seed_feat)
    td_stage2_input = append_feature_if_present(td_stage2_input, blurry_seed_feat)
    fit_ridge_or_raise(args, td_stage2_input, target_cfg["tensor"], td_stage2_weight, target_cfg["normalize_input"], device)
    td_stage2_pred = predict_saved_target(args, target_name, td_stage2_input, device, weight_path_override=td_stage2_weight)
    td_stage2_feat = reduce_iterrefine_feature(args, target_name, td_stage2_pred)
    td_stage2_feat = maybe_add_iterrefine_noise(args, target_name, td_stage2_feat, training=True)

    td_final_input = concatenate_feature_inputs(early, td_stage2_feat)
    td_final_input = append_feature_if_present(td_final_input, blurry_seed_feat)
    fit_ridge_or_raise(args, td_final_input, target_cfg["tensor"], td_final_weight, target_cfg["normalize_input"], device)

    if target_name == "text":
        alpha = args.iterrefine_text_alpha
    elif target_name == "image":
        alpha = args.iterrefine_image_alpha
    else:
        alpha = args.iterrefine_blurry_alpha
    print(
        f"Iterative refinement enabled for {target_name}: "
        f"BU=early->mid->high, TD=high->text->mid->early, blurry_anchor={'on' if blurry_seed_feat is not None else 'off'}, "
        f"noise_std={get_iterrefine_noise_std(args, target_name):.3f}, "
        f"alpha={alpha:.3f}, beta={1.0 - alpha:.3f}"
    )


def predict_iterrefine_target(args, target_name, device):
    stage_inputs = getattr(args, "iterrefine_stage_infer", None)
    if stage_inputs is None:
        raise ValueError("Missing iterrefine_stage_infer inputs.")

    early = stage_inputs["early"]
    mid = stage_inputs["mid"]
    high = stage_inputs["high"]

    bu_stage1_weight = get_aux_target_weight_path(args, target_name, "iterrefine_bu_stage1")
    bu_stage2_weight = get_aux_target_weight_path(args, target_name, "iterrefine_bu_stage2")
    bu_final_weight = get_aux_target_weight_path(args, target_name, "iterrefine_bupath")
    td_seed_weight = get_aux_target_weight_path(args, "text", "iterrefine_td_seed")
    blurry_seed_weight = get_aux_target_weight_path(args, "blurry", "iterrefine_bu_seed")
    td_stage2_weight = get_aux_target_weight_path(args, target_name, "iterrefine_td_stage2")
    td_final_weight = get_aux_target_weight_path(args, target_name, "iterrefine_tdpath")

    bu_stage1_pred = predict_saved_target(args, target_name, early, device, weight_path_override=bu_stage1_weight)
    bu_stage1_feat = reduce_iterrefine_feature(args, target_name, bu_stage1_pred)
    bu_stage1_feat = maybe_add_iterrefine_noise(args, target_name, bu_stage1_feat, training=False)
    bu_stage2_input = concatenate_feature_inputs(mid, bu_stage1_feat)
    blurry_seed_feat = None
    if args.blurry_recon and blurry_seed_weight.exists():
        blurry_seed_pred = predict_saved_target(args, "blurry", early, device, weight_path_override=blurry_seed_weight)
        blurry_seed_feat = reduce_iterrefine_feature(args, "blurry", blurry_seed_pred)
        bu_stage2_input = append_feature_if_present(bu_stage2_input, blurry_seed_feat)
    bu_stage2_pred = predict_saved_target(args, target_name, bu_stage2_input, device, weight_path_override=bu_stage2_weight)
    bu_stage2_feat = reduce_iterrefine_feature(args, target_name, bu_stage2_pred)
    bu_stage2_feat = maybe_add_iterrefine_noise(args, target_name, bu_stage2_feat, training=False)
    bu_final_input = concatenate_feature_inputs(high, bu_stage2_feat)
    td_seed_pred = predict_saved_target(args, "text", high, device, weight_path_override=td_seed_weight)
    td_seed_feat = reduce_iterrefine_feature(args, "text", td_seed_pred)
    td_seed_feat = maybe_add_iterrefine_noise(args, "text", td_seed_feat, training=False)
    bu_final_input = append_feature_if_present(bu_final_input, td_seed_feat)
    bu_final_input = append_feature_if_present(bu_final_input, blurry_seed_feat)
    pred_bu = predict_saved_target(args, target_name, bu_final_input, device, weight_path_override=bu_final_weight)

    td_stage2_input = concatenate_feature_inputs(mid, td_seed_feat)
    td_stage2_input = append_feature_if_present(td_stage2_input, blurry_seed_feat)
    td_stage2_pred = predict_saved_target(args, target_name, td_stage2_input, device, weight_path_override=td_stage2_weight)
    td_stage2_feat = reduce_iterrefine_feature(args, target_name, td_stage2_pred)
    td_stage2_feat = maybe_add_iterrefine_noise(args, target_name, td_stage2_feat, training=False)
    td_final_input = concatenate_feature_inputs(early, td_stage2_feat)
    td_final_input = append_feature_if_present(td_final_input, blurry_seed_feat)
    pred_td = predict_saved_target(args, target_name, td_final_input, device, weight_path_override=td_final_weight)

    if target_name == "text":
        alpha = args.iterrefine_text_alpha
    elif target_name == "image":
        alpha = args.iterrefine_image_alpha
    else:
        alpha = args.iterrefine_blurry_alpha
    print(
        f"Iterative refinement inference for {target_name}: "
        f"BU=early->mid->high, TD=high->text->mid->early, blurry_anchor={'on' if blurry_seed_feat is not None else 'off'}, "
        f"noise_std={get_iterrefine_noise_std(args, target_name) * max(args.iterrefine_noise_inference_scale, 0.0):.3f}, "
        f"alpha={alpha}, beta={1.0 - alpha}"
    )
    return alpha * pred_bu + (1.0 - alpha) * pred_td


def load_train_captions(args):
    if args.caption_type == "schmedium":
        captions_small = np.load(f"{args.data_path}/preprocessed_data/short_length_captions.npy", allow_pickle=True)
        captions_medium = np.load(f"{args.data_path}/preprocessed_data/mid_length_captions_73K.npy", allow_pickle=True)
        mask = np.random.rand(len(captions_small)) > 0.5
        return np.where(mask, captions_small, captions_medium)

    if args.caption_type == "coco":
        caption_file = "annots_73k.npy"
        return np.load(f"{args.data_path}/preprocessed_data/{caption_file}", allow_pickle=True)
    if args.caption_type == "short":
        return np.load(f"{args.data_path}/preprocessed_data/short_length_captions.npy", allow_pickle=True)

    caption_candidates = [
        Path(args.data_path) / "preprocessed_data" / "mid_length_captions_73K.npy",
        Path(args.data_path) / "mid_length_captions_73K.npy",
    ]
    for caption_path in caption_candidates:
        if caption_path.exists():
            return np.load(caption_path, allow_pickle=True)
    return np.load(f"{args.data_path}/preprocessed_data/mid_length_captions_73K.npy", allow_pickle=True)


def ensure_git_features(args, device):
    feature_path = Path(args.data_path) / "git_image_features.hdf5"
    if feature_path.exists():
        print(f"{feature_path.name} already exists")
        return feature_path

    print("Creating GIT image features...")
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained("microsoft/git-large-coco")
    git_text_model = GitForCausalLMClipEmb.from_pretrained("microsoft/git-large-coco")
    git_text_model.to(device)
    git_text_model.eval().requires_grad_(False)

    with h5py.File(f"{args.data_path}/coco_images_224_float16.hdf5", "r") as f:
        beta_images = f["images"]
        git_images = []
        for i, image in enumerate(tqdm(beta_images, desc="Encoding all NSD images with GIT")):
            pil_image = (image.transpose((1, 2, 0)) * 255).astype(np.uint8)
            inputs = processor(images=pil_image, return_tensors="pt").pixel_values.to(device)
            outputs = git_text_model.git.image_encoder(inputs).last_hidden_state
            if i < 3:
                generated_ids = git_text_model.generate(pixel_values=outputs, max_length=args.recon_caption_max_length)
                print(processor.batch_decode(generated_ids, skip_special_tokens=True))
            git_images.append(outputs.detach().cpu().numpy())

    with h5py.File(feature_path, "w") as f:
        f.create_dataset("features", data=np.array(git_images))
    return feature_path


def build_train_targets(args, device):
    x_train, valid_nsd_ids_train, train_images, train_captions = load_train_images_and_captions(args)
    print(f"Loaded train betas: {tuple(x_train.shape)}")

    clip_extractor = SC_Reconstructor(compile_models=False, embedder_only=True, device=device, cache_dir=args.cache_dir)
    vdvae = VDVAE(device=device, cache_dir=args.cache_dir) if args.blurry_recon else None
    embedding_dir = get_train_embedding_dir(args)
    embedding_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.num_sessions}sess"
    text_embedding_variant = get_text_embedding_variant(args.caption_type)
    emb_batch_size = 50

    requested_targets = get_requested_train_targets(args)
    targets = {}

    if "image" in requested_targets:
        image_path = embedding_dir / f"{IMAGE_EMBEDDING_VARIANT}_image_embeddings_train_{suffix}.pt"
        if image_path.exists():
            clip_image_train = torch.load(image_path)
        else:
            print("Generating image embeddings...")
            clip_image_train = torch.zeros((len(train_images), CLIP_SEQ_DIM, CLIP_EMB_DIM)).to("cpu")
            for start in tqdm(range(0, len(train_images), emb_batch_size), desc="Image embeddings"):
                batch = train_images[start:start + emb_batch_size]
                batch_list = [transforms.ToPILImage()(img) for img in batch]
                clip_image_train[start:start + len(batch)] = clip_extractor.embed_image(batch_list).to("cpu")
            torch.save(clip_image_train, image_path)
        targets["image"] = {
            "tensor": clip_image_train,
            "shape": (CLIP_SEQ_DIM, CLIP_EMB_DIM),
            "weight_path": get_target_weight_path(args, "image"),
            "normalize_input": False,
        }

    if "text" in requested_targets:
        text_path = embedding_dir / f"{text_embedding_variant}_text_embeddings_train_{suffix}.pt"
        if text_path.exists():
            clip_text_train = torch.load(text_path)
        else:
            print("Generating text embeddings...")
            clip_text_train = torch.zeros((len(train_captions), CLIP_TEXT_SEQ_DIM, CLIP_TEXT_EMB_DIM)).to("cpu")
            for start in tqdm(range(0, len(train_captions), emb_batch_size), desc="Text embeddings"):
                batch_captions = train_captions[start:start + emb_batch_size].tolist()
                clip_text_train[start:start + len(batch_captions)] = clip_extractor.embed_text(batch_captions).to("cpu")
            torch.save(clip_text_train, text_path)
        targets["text"] = {
            "tensor": clip_text_train,
            "shape": (CLIP_TEXT_SEQ_DIM, CLIP_TEXT_EMB_DIM),
            "weight_path": get_target_weight_path(args, "text"),
            "normalize_input": False,
        }

    if "blurry" in requested_targets:
        latent_path = embedding_dir / f"{LATENT_EMBEDDING_VARIANT}_latent_embeddings_train_{suffix}.pt"
        if latent_path.exists():
            vae_image_train = torch.load(latent_path)
        else:
            print("Generating VDVAE latent embeddings...")
            vae_image_train = torch.zeros((len(train_images), LATENT_EMB_DIM)).to("cpu")
            for i in tqdm(range(len(train_images)), desc="VDVAE embeddings"):
                img = transforms.ToPILImage()(train_images[i])
                vae_image_train[i:i + 1] = vdvae.embed_latent(img).reshape(-1, LATENT_EMB_DIM).to("cpu")
            torch.save(vae_image_train, latent_path)
        targets["blurry"] = {
            "tensor": vae_image_train,
            "shape": (LATENT_EMB_DIM,),
            "weight_path": get_target_weight_path(args, "blurry"),
            "normalize_input": False,
        }

    if "retrieval" in requested_targets:
        retrieval_path = embedding_dir / f"{RETRIEVAL_EMBEDDING_VARIANT}_retrieval_embeddings_train_{suffix}.pt"
        if retrieval_path.exists():
            retrieval_image_train = torch.load(retrieval_path)
        else:
            print("Generating retrieval embeddings...")
            retrieval_image_train = torch.zeros((len(train_images), RETRIEVAL_SEQ_DIM, RETRIEVAL_EMB_DIM)).to("cpu")
            for start in tqdm(range(0, len(train_images), emb_batch_size), desc="Retrieval embeddings"):
                batch = train_images[start:start + emb_batch_size]
                batch_list = [transforms.ToPILImage()(img) for img in batch]
                retrieval_image_train[start:start + len(batch)] = clip_extractor.embed_image(batch_list, hidden=True).to("cpu")
            retrieval_image_train = torch.nn.functional.normalize(retrieval_image_train, p=2, dim=2)
            torch.save(retrieval_image_train, retrieval_path)
        targets["retrieval"] = {
            "tensor": retrieval_image_train,
            "shape": (RETRIEVAL_SEQ_DIM, RETRIEVAL_EMB_DIM),
            "weight_path": get_target_weight_path(args, "retrieval"),
            "normalize_input": True,
        }

    if "prompt" in requested_targets:
        git_path = embedding_dir / f"{PROMPT_EMBEDDING_VARIANT}_prompt_embeddings_train_{suffix}.pt"
        if git_path.exists():
            train_git_images = torch.load(git_path)
        else:
            ensure_git_features(args, device)
            with h5py.File(f"{args.data_path}/git_image_features.hdf5", "r") as f:
                git_features = f["features"][:]
            train_git_images = torch.zeros((len(valid_nsd_ids_train), GIT_SEQ_DIM, GIT_EMB_DIM))
            for i, idx in enumerate(valid_nsd_ids_train):
                train_git_images[i] = torch.from_numpy(git_features[idx])
            torch.save(train_git_images, git_path)
        targets["prompt"] = {
            "tensor": train_git_images,
            "shape": (GIT_SEQ_DIM, GIT_EMB_DIM),
            "weight_path": get_target_weight_path(args, "prompt"),
            "normalize_input": False,
        }

    if getattr(args, "gap_soft_targets", False):
        uncertainty, gap_pred_outputs = estimate_gap_uncertainty(args, x_train, targets, device)
        targets = apply_gap_soft_targeting(args, targets, uncertainty, gap_pred_outputs)
        print(
            "Applied uncertainty-aware target softening: "
            f"source_checkpoint={getattr(args, 'gap_source_checkpoint', None) or args.checkpoint_name or args.model_name}, "
            f"targets={sorted(set(getattr(args, 'gap_soften_targets', ['image', 'blurry'])) & set(targets.keys()))}, "
            f"uncertainty_mean={uncertainty.mean().item():.4f}, "
            f"uncertainty_std={uncertainty.std().item():.4f}"
        )

    return x_train, targets


def get_ridge_torch_dtype(dtype_name):
    if dtype_name == "float32":
        return torch.float32
    if dtype_name == "float64":
        return torch.float64
    raise ValueError(f"Unsupported ridge_torch_dtype: {dtype_name}")


def fit_ridge_chunked_sklearn(x_train, target_tensor, weight_path, alpha, chunk_size, normalize_input=False):
    x_np = x_train
    if normalize_input:
        x_np = torch.nn.functional.normalize(x_np, p=2, dim=1)
    x_np = np.asarray(x_np, dtype=np.float64, order="C").copy()

    y_np = target_tensor.reshape(len(target_tensor), -1)
    y_np = np.asarray(y_np, dtype=np.float64, order="C").copy()

    n_outputs = y_np.shape[1]
    n_features = x_np.shape[1]
    ridge_weights = np.zeros((n_outputs, n_features), dtype=np.float32)
    ridge_biases = np.zeros((n_outputs,), dtype=np.float32)

    for start in range(0, n_outputs, chunk_size):
        end = min(start + chunk_size, n_outputs)
        print(f"Training {weight_path.name} [sklearn]: chunk {start}:{end} / {n_outputs}")
        model = Ridge(alpha=alpha, solver="cholesky")
        model.fit(x_np, y_np[:, start:end])
        ridge_weights[start:end] = model.coef_
        ridge_biases[start:end] = model.intercept_

    with open(weight_path, "wb") as f:
        pickle.dump({"coef": ridge_weights, "intercept": ridge_biases}, f)


def fit_ridge_chunked_torch(
    x_train,
    target_tensor,
    weight_path,
    alpha,
    chunk_size,
    device,
    normalize_input=False,
    dtype=torch.float32,
    consistency_pairs=None,
    consistency_lambda=0.0,
):
    x = torch.as_tensor(x_train, dtype=dtype)
    if normalize_input:
        x = torch.nn.functional.normalize(x, p=2, dim=1)
    x = x.to(device)

    y = torch.as_tensor(target_tensor, dtype=dtype).reshape(len(target_tensor), -1)
    n_outputs = y.shape[1]
    n_features = x.shape[1]
    ridge_weights = np.zeros((n_outputs, n_features), dtype=np.float32)
    ridge_biases = np.zeros((n_outputs,), dtype=np.float32)

    x_mean = x.mean(dim=0, keepdim=True)
    x_centered = x - x_mean
    gram = x_centered.T @ x_centered
    eye = torch.eye(n_features, device=device, dtype=dtype)
    system = gram + alpha * eye
    if consistency_pairs is not None and consistency_lambda > 0:
        pair_index = torch.as_tensor(consistency_pairs, dtype=torch.long, device=device)
        if pair_index.numel() > 0:
            deltas = x_centered.index_select(0, pair_index[:, 0]) - x_centered.index_select(0, pair_index[:, 1])
            system = system + consistency_lambda * (deltas.T @ deltas)
    chol, info = torch.linalg.cholesky_ex(system)
    use_cholesky = bool(torch.all(info == 0).item())

    for start in range(0, n_outputs, chunk_size):
        end = min(start + chunk_size, n_outputs)
        print(f"Training {weight_path.name} [torch:{device}]: chunk {start}:{end} / {n_outputs}")
        y_chunk = y[:, start:end].to(device)
        y_mean = y_chunk.mean(dim=0, keepdim=True)
        y_centered = y_chunk - y_mean
        rhs = x_centered.T @ y_centered
        if use_cholesky:
            coef = torch.cholesky_solve(rhs, chol)
        else:
            coef = torch.linalg.solve(system, rhs)
        intercept = y_mean.squeeze(0) - x_mean.squeeze(0) @ coef
        ridge_weights[start:end] = coef.T.detach().cpu().to(torch.float32).numpy()
        ridge_biases[start:end] = intercept.detach().cpu().to(torch.float32).numpy()

    with open(weight_path, "wb") as f:
        pickle.dump({"coef": ridge_weights, "intercept": ridge_biases}, f)


def fit_ridge_chunked(
    x_train,
    target_tensor,
    weight_path,
    alpha,
    chunk_size,
    normalize_input=False,
    backend="sklearn",
    device="cpu",
    torch_dtype_name="float32",
    consistency_pairs=None,
    consistency_lambda=0.0,
):
    if consistency_lambda > 0 and backend != "torch":
        raise ValueError("ridge_consistency_lambda > 0 is currently supported only with --ridge_backend torch.")
    if backend == "sklearn":
        fit_ridge_chunked_sklearn(
            x_train=x_train,
            target_tensor=target_tensor,
            weight_path=weight_path,
            alpha=alpha,
            chunk_size=chunk_size,
            normalize_input=normalize_input,
        )
        return

    if backend == "torch":
        fit_ridge_chunked_torch(
            x_train=x_train,
            target_tensor=target_tensor,
            weight_path=weight_path,
            alpha=alpha,
            chunk_size=chunk_size,
            device=device,
            normalize_input=normalize_input,
            dtype=get_ridge_torch_dtype(torch_dtype_name),
            consistency_pairs=consistency_pairs,
            consistency_lambda=consistency_lambda,
        )
        return

    raise ValueError(f"Unsupported ridge backend: {backend}")


def fit_rrr(
    x_train,
    target_tensor,
    weight_path,
    alpha,
    rank,
    fit_max_samples,
    seed,
    normalize_input=False,
):
    x_np = x_train
    if normalize_input:
        x_np = torch.nn.functional.normalize(x_np, p=2, dim=1)
    x_np = np.asarray(x_np, dtype=np.float64, order="C").copy()

    y_np = target_tensor.reshape(len(target_tensor), -1)
    y_np = np.asarray(y_np, dtype=np.float32, order="C")
    y_mean = y_np.mean(axis=0, keepdims=True)
    y_centered = y_np - y_mean

    max_rank = int(min(rank, y_centered.shape[0] - 1, y_centered.shape[1]))
    if max_rank < 1:
        raise ValueError(
            f"Invalid rrr_rank={rank} for target with shape {tuple(target_tensor.shape)}. "
            "The effective rank must be at least 1."
        )

    fit_rows = min(len(y_centered), int(fit_max_samples)) if fit_max_samples and fit_max_samples > 0 else len(y_centered)
    if fit_rows < len(y_centered):
        rng = np.random.default_rng(seed)
        fit_idx = np.sort(rng.choice(len(y_centered), size=fit_rows, replace=False))
        y_fit = y_centered[fit_idx]
    else:
        y_fit = y_centered

    print(
        f"Training {weight_path.name} [rrr]: rank={max_rank}, "
        f"fit_rows={len(y_fit)} / {len(y_centered)}, output_dim={y_centered.shape[1]}"
    )
    projector = PCA(n_components=max_rank, svd_solver="randomized", random_state=seed)
    projector.fit(y_fit)
    z_targets = projector.transform(y_centered).astype(np.float32, copy=False)

    model = Ridge(alpha=alpha, solver="cholesky")
    model.fit(x_np, z_targets)

    with open(weight_path, "wb") as f:
        pickle.dump(
            {
                "coef": np.asarray(model.coef_, dtype=np.float32),
                "intercept": np.asarray(model.intercept_, dtype=np.float32),
                "components": np.asarray(projector.components_, dtype=np.float32),
                "target_mean": np.asarray(y_mean.squeeze(0), dtype=np.float32),
                "rank": max_rank,
            },
            f,
        )


def fit_standard_encoder(
    args,
    x_train,
    target_tensor,
    weight_path,
    shape,
    normalize_input,
    device,
    consistency_pairs=None,
    consistency_lambda=0.0,
):
    if args.encoder_type == "ridge":
        fit_ridge_chunked(
            x_train=x_train,
            target_tensor=target_tensor,
            weight_path=weight_path,
            alpha=args.weight_decay,
            chunk_size=args.ridge_chunk_size,
            normalize_input=normalize_input,
            backend=args.ridge_backend,
            device=device,
            torch_dtype_name=args.ridge_torch_dtype,
            consistency_pairs=consistency_pairs,
            consistency_lambda=consistency_lambda,
        )
        return
    if args.encoder_type == "rrr":
        fit_rrr(
            x_train=x_train,
            target_tensor=target_tensor,
            weight_path=weight_path,
            alpha=args.weight_decay,
            rank=args.rrr_rank,
            fit_max_samples=args.rrr_fit_max_samples,
            seed=args.seed,
            normalize_input=normalize_input,
        )
        return
    if args.encoder_type == "roi_gnn":
        fit_roi_graph(
            train_inputs=getattr(args, "roi_graph_train_inputs", None),
            target_tensor=target_tensor,
            weight_path=weight_path,
            shape=shape,
            normalize_input=normalize_input,
            args=args,
            device=device,
        )
        return
    if args.encoder_type == "roi_joint_mlp":
        fit_roi_joint_mlp(
            train_inputs=getattr(args, "roi_joint_train_inputs", None),
            target_tensor=target_tensor,
            weight_path=weight_path,
            shape=shape,
            normalize_input=normalize_input,
            args=args,
            device=device,
        )
        return
    fit_mlp(
        x_train=x_train,
        target_tensor=target_tensor,
        weight_path=weight_path,
        shape=shape,
        normalize_input=normalize_input,
        args=args,
        device=device,
    )


def maybe_normalize_inputs(x, normalize_input):
    if normalize_input:
        return torch.nn.functional.normalize(x, p=2, dim=1)
    return x


def compute_standardization_stats(x):
    mean = x.mean(dim=0)
    std = x.std(dim=0)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    return mean, std


def standardize_tensor(x, mean, std):
    mean = mean.to(device=x.device, dtype=x.dtype)
    std = std.to(device=x.device, dtype=x.dtype)
    return (x - mean) / std


def fit_mlp(x_train, target_tensor, weight_path, shape, normalize_input, args, device):
    x_train = torch.as_tensor(x_train, dtype=torch.float32)
    x_train = maybe_normalize_inputs(x_train, normalize_input)
    y_train = torch.as_tensor(target_tensor, dtype=torch.float32).reshape(len(target_tensor), -1)

    n_samples = len(x_train)
    val_size = int(round(n_samples * args.mlp_val_ratio))
    if n_samples >= 20:
        val_size = max(1, val_size)
    else:
        val_size = 0
    if val_size >= n_samples:
        val_size = n_samples - 1

    generator = torch.Generator().manual_seed(args.seed)
    permutation = torch.randperm(n_samples, generator=generator)
    val_idx = permutation[:val_size]
    train_idx = permutation[val_size:]
    if len(train_idx) == 0:
        train_idx = permutation
        val_idx = permutation[:0]

    x_fit = x_train[train_idx]
    y_fit = y_train[train_idx]
    x_mean, x_std = compute_standardization_stats(x_fit)
    y_mean, y_std = compute_standardization_stats(y_fit)

    x_train_std = standardize_tensor(x_train, x_mean, x_std)
    y_train_std = standardize_tensor(y_train, y_mean, y_std)

    model = VoxelMLP(
        input_dim=x_train.shape[1],
        output_dim=y_train.shape[1],
        hidden_dim=args.mlp_hidden_dim,
        num_layers=args.mlp_num_layers,
        dropout=args.mlp_dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.mlp_lr, weight_decay=args.mlp_weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    batch_size = min(args.mlp_batch_size, len(train_idx))
    best_state_dict = None
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(args.mlp_epochs):
        model.train()
        train_perm = train_idx[torch.randperm(len(train_idx), generator=generator)]
        epoch_loss = 0.0
        sample_count = 0
        for start in range(0, len(train_perm), batch_size):
            batch_idx = train_perm[start:start + batch_size]
            batch_x = x_train_std[batch_idx].to(device)
            batch_y = y_train_std[batch_idx].to(device)

            optimizer.zero_grad(set_to_none=True)
            preds = model(batch_x)
            loss = loss_fn(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_n = len(batch_idx)
            epoch_loss += loss.item() * batch_n
            sample_count += batch_n

        train_loss = epoch_loss / max(sample_count, 1)

        model.eval()
        with torch.no_grad():
            if len(val_idx) > 0:
                val_preds = []
                for start in range(0, len(val_idx), batch_size):
                    batch_idx = val_idx[start:start + batch_size]
                    batch_x = x_train_std[batch_idx].to(device)
                    val_preds.append(model(batch_x).cpu())
                val_preds = torch.cat(val_preds, dim=0)
                val_loss = loss_fn(val_preds, y_train_std[val_idx]).item()
            else:
                train_eval_preds = []
                for start in range(0, len(train_idx), batch_size):
                    batch_idx = train_idx[start:start + batch_size]
                    batch_x = x_train_std[batch_idx].to(device)
                    train_eval_preds.append(model(batch_x).cpu())
                train_eval_preds = torch.cat(train_eval_preds, dim=0)
                val_loss = loss_fn(train_eval_preds, y_train_std[train_idx]).item()

        scheduler.step(val_loss)
        improved = val_loss < (best_val_loss - args.mlp_min_delta)
        if improved:
            best_val_loss = val_loss
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 0 or (epoch + 1) % 10 == 0 or improved:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"MLP epoch {epoch + 1}/{args.mlp_epochs}: "
                f"train={train_loss:.6f} val={val_loss:.6f} lr={lr:.2e}"
            )

        if epochs_without_improvement >= args.mlp_patience:
            print(f"Early stopping at epoch {epoch + 1}; best_val={best_val_loss:.6f}")
            break

    if best_state_dict is None:
        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    torch.save(
        {
            "state_dict": best_state_dict,
            "input_dim": x_train.shape[1],
            "output_dim": y_train.shape[1],
            "shape": shape,
            "normalize_input": normalize_input,
            "hidden_dim": args.mlp_hidden_dim,
            "num_layers": args.mlp_num_layers,
            "dropout": args.mlp_dropout,
            "x_mean": x_mean,
            "x_std": x_std,
            "y_mean": y_mean,
            "y_std": y_std,
            "best_val_loss": best_val_loss,
        },
        weight_path,
    )


def fit_roi_graph(train_inputs, target_tensor, weight_path, shape, normalize_input, args, device):
    if train_inputs is None:
        raise ValueError("roi_gnn requires ROI-prepared hierarchical inputs. Please run it through pipeline_hierarchy.py.")

    early = torch.as_tensor(train_inputs["early"], dtype=torch.float32)
    mid = torch.as_tensor(train_inputs["mid"], dtype=torch.float32)
    high = torch.as_tensor(train_inputs["high"], dtype=torch.float32)
    if normalize_input:
        early = maybe_normalize_inputs(early, True)
        mid = maybe_normalize_inputs(mid, True)
        high = maybe_normalize_inputs(high, True)
    y_train = torch.as_tensor(target_tensor, dtype=torch.float32).reshape(len(target_tensor), -1)

    n_samples = len(y_train)
    val_size = int(round(n_samples * args.mlp_val_ratio))
    if n_samples >= 20:
        val_size = max(1, val_size)
    else:
        val_size = 0
    if val_size >= n_samples:
        val_size = n_samples - 1

    generator = torch.Generator().manual_seed(args.seed)
    permutation = torch.randperm(n_samples, generator=generator)
    val_idx = permutation[:val_size]
    train_idx = permutation[val_size:]
    if len(train_idx) == 0:
        train_idx = permutation
        val_idx = permutation[:0]

    early_fit = early[train_idx]
    mid_fit = mid[train_idx]
    high_fit = high[train_idx]
    y_fit = y_train[train_idx]

    early_mean, early_std = compute_standardization_stats(early_fit)
    mid_mean, mid_std = compute_standardization_stats(mid_fit)
    high_mean, high_std = compute_standardization_stats(high_fit)
    y_mean, y_std = compute_standardization_stats(y_fit)

    early_std_all = standardize_tensor(early, early_mean, early_std)
    mid_std_all = standardize_tensor(mid, mid_mean, mid_std)
    high_std_all = standardize_tensor(high, high_mean, high_std)
    y_train_std = standardize_tensor(y_train, y_mean, y_std)

    model = ROIHierarchyGNN(
        early_dim=early.shape[1],
        mid_dim=mid.shape[1],
        high_dim=high.shape[1],
        output_dim=y_train.shape[1],
        hidden_dim=args.roi_graph_hidden_dim,
        dropout=args.roi_graph_dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.mlp_lr, weight_decay=args.mlp_weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    batch_size = min(args.mlp_batch_size, len(train_idx))
    best_state_dict = None
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(args.mlp_epochs):
        model.train()
        train_perm = train_idx[torch.randperm(len(train_idx), generator=generator)]
        epoch_loss = 0.0
        sample_count = 0
        for start in range(0, len(train_perm), batch_size):
            batch_idx = train_perm[start:start + batch_size]
            batch_early = early_std_all[batch_idx].to(device)
            batch_mid = mid_std_all[batch_idx].to(device)
            batch_high = high_std_all[batch_idx].to(device)
            batch_y = y_train_std[batch_idx].to(device)

            optimizer.zero_grad(set_to_none=True)
            preds = model(batch_early, batch_mid, batch_high)
            loss = loss_fn(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_n = len(batch_idx)
            epoch_loss += loss.item() * batch_n
            sample_count += batch_n

        train_loss = epoch_loss / max(sample_count, 1)
        model.eval()
        with torch.no_grad():
            if len(val_idx) > 0:
                val_preds = []
                for start in range(0, len(val_idx), batch_size):
                    batch_idx = val_idx[start:start + batch_size]
                    val_preds.append(
                        model(
                            early_std_all[batch_idx].to(device),
                            mid_std_all[batch_idx].to(device),
                            high_std_all[batch_idx].to(device),
                        ).cpu()
                    )
                val_preds = torch.cat(val_preds, dim=0)
                val_loss = loss_fn(val_preds, y_train_std[val_idx]).item()
            else:
                train_eval_preds = []
                for start in range(0, len(train_idx), batch_size):
                    batch_idx = train_idx[start:start + batch_size]
                    train_eval_preds.append(
                        model(
                            early_std_all[batch_idx].to(device),
                            mid_std_all[batch_idx].to(device),
                            high_std_all[batch_idx].to(device),
                        ).cpu()
                    )
                train_eval_preds = torch.cat(train_eval_preds, dim=0)
                val_loss = loss_fn(train_eval_preds, y_train_std[train_idx]).item()

        scheduler.step(val_loss)
        improved = val_loss < (best_val_loss - args.mlp_min_delta)
        if improved:
            best_val_loss = val_loss
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 0 or (epoch + 1) % 10 == 0 or improved:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"ROI-GNN epoch {epoch + 1}/{args.mlp_epochs}: "
                f"train={train_loss:.6f} val={val_loss:.6f} lr={lr:.2e}"
            )

        if epochs_without_improvement >= args.mlp_patience:
            print(f"Early stopping at epoch {epoch + 1}; best_val={best_val_loss:.6f}")
            break

    if best_state_dict is None:
        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    torch.save(
        {
            "state_dict": best_state_dict,
            "early_dim": early.shape[1],
            "mid_dim": mid.shape[1],
            "high_dim": high.shape[1],
            "output_dim": y_train.shape[1],
            "shape": shape,
            "normalize_input": normalize_input,
            "hidden_dim": args.roi_graph_hidden_dim,
            "dropout": args.roi_graph_dropout,
            "early_mean": early_mean,
            "early_std": early_std,
            "mid_mean": mid_mean,
            "mid_std": mid_std,
            "high_mean": high_mean,
            "high_std": high_std,
            "y_mean": y_mean,
            "y_std": y_std,
            "best_val_loss": best_val_loss,
        },
        weight_path,
    )


def fit_roi_joint_mlp(train_inputs, target_tensor, weight_path, shape, normalize_input, args, device):
    if train_inputs is None:
        raise ValueError("roi_joint_mlp requires ROI-prepared hierarchical inputs. Please run it through pipeline_hierarchy.py.")
    gate_targets = train_inputs.get("gate_targets")
    if gate_targets is None:
        raise ValueError("roi_joint_mlp requires teacher-supervised gate targets.")

    early = torch.as_tensor(train_inputs["early"], dtype=torch.float32)
    mid = torch.as_tensor(train_inputs["mid"], dtype=torch.float32)
    high = torch.as_tensor(train_inputs["high"], dtype=torch.float32)
    gate_targets = torch.as_tensor(gate_targets, dtype=torch.float32)
    if normalize_input:
        early = maybe_normalize_inputs(early, True)
        mid = maybe_normalize_inputs(mid, True)
        high = maybe_normalize_inputs(high, True)
    y_train = torch.as_tensor(target_tensor, dtype=torch.float32).reshape(len(target_tensor), -1)

    n_samples = len(y_train)
    val_size = int(round(n_samples * args.mlp_val_ratio))
    if n_samples >= 20:
        val_size = max(1, val_size)
    else:
        val_size = 0
    if val_size >= n_samples:
        val_size = n_samples - 1

    generator = torch.Generator().manual_seed(args.seed)
    permutation = torch.randperm(n_samples, generator=generator)
    val_idx = permutation[:val_size]
    train_idx = permutation[val_size:]
    if len(train_idx) == 0:
        train_idx = permutation
        val_idx = permutation[:0]

    early_mean, early_std = compute_standardization_stats(early[train_idx])
    mid_mean, mid_std = compute_standardization_stats(mid[train_idx])
    high_mean, high_std = compute_standardization_stats(high[train_idx])
    y_mean, y_std = compute_standardization_stats(y_train[train_idx])

    early_std_all = standardize_tensor(early, early_mean, early_std)
    mid_std_all = standardize_tensor(mid, mid_mean, mid_std)
    high_std_all = standardize_tensor(high, high_mean, high_std)
    y_train_std = standardize_tensor(y_train, y_mean, y_std)

    model = ROIJointGateMLP(
        early_dim=early.shape[1],
        mid_dim=mid.shape[1],
        high_dim=high.shape[1],
        output_dim=y_train.shape[1],
        hidden_dim=args.roi_joint_hidden_dim,
        dropout=args.roi_joint_dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.mlp_lr, weight_decay=args.mlp_weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    pred_loss_fn = nn.SmoothL1Loss(beta=0.5)
    gate_loss_fn = nn.SmoothL1Loss(beta=0.25)

    batch_size = min(args.mlp_batch_size, len(train_idx))
    best_state_dict = None
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(args.mlp_epochs):
        model.train()
        train_perm = train_idx[torch.randperm(len(train_idx), generator=generator)]
        epoch_loss = 0.0
        sample_count = 0
        for start in range(0, len(train_perm), batch_size):
            batch_idx = train_perm[start:start + batch_size]
            batch_early = early_std_all[batch_idx].to(device)
            batch_mid = mid_std_all[batch_idx].to(device)
            batch_high = high_std_all[batch_idx].to(device)
            batch_y = y_train_std[batch_idx].to(device)
            batch_gate = gate_targets[batch_idx].to(device)

            optimizer.zero_grad(set_to_none=True)
            preds, gates = model(
                batch_early,
                batch_mid,
                batch_high,
                gate_temperature=args.roi_joint_gate_temperature,
                gate_min=args.roi_joint_gate_min,
                gate_max=args.roi_joint_gate_max,
            )
            pred_loss = pred_loss_fn(preds, batch_y)
            gate_loss = gate_loss_fn(gates, batch_gate)
            loss = pred_loss + float(args.roi_joint_gate_loss_weight) * gate_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_n = len(batch_idx)
            epoch_loss += loss.item() * batch_n
            sample_count += batch_n

        train_loss = epoch_loss / max(sample_count, 1)
        model.eval()
        with torch.no_grad():
            eval_idx = val_idx if len(val_idx) > 0 else train_idx
            val_preds = []
            val_gates = []
            for start in range(0, len(eval_idx), batch_size):
                batch_idx = eval_idx[start:start + batch_size]
                preds, gates = model(
                    early_std_all[batch_idx].to(device),
                    mid_std_all[batch_idx].to(device),
                    high_std_all[batch_idx].to(device),
                    gate_temperature=args.roi_joint_gate_temperature,
                    gate_min=args.roi_joint_gate_min,
                    gate_max=args.roi_joint_gate_max,
                )
                val_preds.append(preds.cpu())
                val_gates.append(gates.cpu())
            val_preds = torch.cat(val_preds, dim=0)
            val_gates = torch.cat(val_gates, dim=0)
            val_pred_loss = pred_loss_fn(val_preds, y_train_std[eval_idx]).item()
            val_gate_loss = gate_loss_fn(val_gates, gate_targets[eval_idx]).item()
            val_loss = val_pred_loss + float(args.roi_joint_gate_loss_weight) * val_gate_loss

        scheduler.step(val_loss)
        improved = val_loss < (best_val_loss - args.mlp_min_delta)
        if improved:
            best_val_loss = val_loss
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 0 or (epoch + 1) % 10 == 0 or improved:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"ROI-joint-MLP epoch {epoch + 1}/{args.mlp_epochs}: "
                f"train={train_loss:.6f} val={val_loss:.6f} "
                f"pred_val={val_pred_loss:.6f} gate_val={val_gate_loss:.6f} lr={lr:.2e}"
            )
        if epochs_without_improvement >= args.mlp_patience:
            print(f"Early stopping at epoch {epoch + 1}; best_val={best_val_loss:.6f}")
            break

    if best_state_dict is None:
        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    torch.save(
        {
            "state_dict": best_state_dict,
            "early_dim": early.shape[1],
            "mid_dim": mid.shape[1],
            "high_dim": high.shape[1],
            "output_dim": y_train.shape[1],
            "shape": shape,
            "normalize_input": normalize_input,
            "hidden_dim": args.roi_joint_hidden_dim,
            "dropout": args.roi_joint_dropout,
            "early_mean": early_mean,
            "early_std": early_std,
            "mid_mean": mid_mean,
            "mid_std": mid_std,
            "high_mean": high_mean,
            "high_std": high_std,
            "y_mean": y_mean,
            "y_std": y_std,
            "gate_temperature": args.roi_joint_gate_temperature,
            "gate_min": args.roi_joint_gate_min,
            "gate_max": args.roi_joint_gate_max,
            "best_val_loss": best_val_loss,
        },
        weight_path,
    )


def get_expected_weight_paths(args):
    selected_targets = get_requested_train_targets(args)
    weight_paths = {}
    bipath_enabled = is_bipath_enabled(args)
    iterrefine_enabled = is_iterrefine_enabled(args)
    iterrefine_targets = set(get_iterrefine_targets(args)) if iterrefine_enabled else set()
    if "image" in selected_targets and not bipath_enabled and (not iterrefine_enabled or "image" not in iterrefine_targets):
        weight_paths["image"] = get_target_weight_path(args, "image")
    if "text" in selected_targets and (not iterrefine_enabled or "text" not in iterrefine_targets):
        weight_paths["text"] = get_target_weight_path(args, "text")
    if "prompt" in selected_targets:
        weight_paths["prompt"] = get_target_weight_path(args, "prompt")
    if "blurry" in selected_targets and (not iterrefine_enabled or "blurry" not in iterrefine_targets):
        weight_paths["blurry"] = get_target_weight_path(args, "blurry")
    if "retrieval" in selected_targets:
        weight_paths["retrieval"] = get_target_weight_path(args, "retrieval")
    if is_topdown_residual_enabled(args):
        semantic_target = args.topdown_residual_semantic_target
        weight_paths[f"topdown_semantic_{semantic_target}"] = get_aux_target_weight_path(
            args,
            semantic_target,
            "topdown_semantic",
        )
        for target_name in get_topdown_residual_downstream_targets(args):
            if target_name in selected_targets:
                weight_paths[f"{target_name}_topdown_base"] = get_aux_target_weight_path(
                    args,
                    target_name,
                    "topdown_base",
                )
    if is_late_fusion_enabled(args):
        semantic_target = args.late_fusion_semantic_target
        weight_paths[f"latefusion_semantic_{semantic_target}"] = get_aux_target_weight_path(
            args,
            semantic_target,
            "latefusion_semantic",
        )
        for target_name in get_late_fusion_downstream_targets(args):
            if target_name in selected_targets:
                weight_paths[f"{target_name}_latefusion_sembranch"] = get_aux_target_weight_path(
                    args,
                    target_name,
                    "latefusion_sembranch",
                )
    if bipath_enabled and "image" in selected_targets:
        weight_paths["image_bu_stage1"] = get_aux_target_weight_path(args, "image", "bipath_bu_stage1")
        weight_paths["image_bu_stage2"] = get_aux_target_weight_path(args, "image", "bipath_bu_stage2")
        weight_paths["image_bupath"] = get_aux_target_weight_path(args, "image", "bupath")
        weight_paths[f"bipath_td_semantic_{args.bipath_td_semantic_target}"] = get_aux_target_weight_path(
            args,
            args.bipath_td_semantic_target,
            "bipath_td_semantic",
        )
        weight_paths["image_td_stage2"] = get_aux_target_weight_path(args, "image", "bipath_td_stage2")
        weight_paths["image_td_generator"] = get_aux_target_weight_path(args, "image", "bipath_td_generator")
        weight_paths["image_td_correction"] = get_aux_target_weight_path(args, "image", "bipath_td_correction")
    if iterrefine_enabled and iterrefine_targets:
        weight_paths["text_iterrefine_td_seed"] = get_aux_target_weight_path(args, "text", "iterrefine_td_seed")
        if "blurry" in selected_targets and "blurry" in iterrefine_targets:
            weight_paths["blurry_iterrefine_bu_seed"] = get_aux_target_weight_path(args, "blurry", "iterrefine_bu_seed")
        for target_name in ("text", "image", "blurry"):
            if target_name in selected_targets and target_name in iterrefine_targets:
                weight_paths[f"{target_name}_iterrefine_bu_stage1"] = get_aux_target_weight_path(
                    args, target_name, "iterrefine_bu_stage1"
                )
                weight_paths[f"{target_name}_iterrefine_bu_stage2"] = get_aux_target_weight_path(
                    args, target_name, "iterrefine_bu_stage2"
                )
                weight_paths[f"{target_name}_iterrefine_bupath"] = get_aux_target_weight_path(
                    args, target_name, "iterrefine_bupath"
                )
                weight_paths[f"{target_name}_iterrefine_td_stage2"] = get_aux_target_weight_path(
                    args, target_name, "iterrefine_td_stage2"
                )
                weight_paths[f"{target_name}_iterrefine_tdpath"] = get_aux_target_weight_path(
                    args, target_name, "iterrefine_tdpath"
                )
    return weight_paths


def run_training(args, device):
    start_time = time.time()
    selected_targets = sorted(get_requested_train_targets(args))
    print(f"Training targets: {', '.join(selected_targets)}")
    existing_weight_paths = get_expected_weight_paths(args)
    if not args.force and all(path.exists() for path in existing_weight_paths.values()):
        print(f"All training weights already exist in {args.train_log_dir}; skipping training.")
        return

    x_train, targets = build_train_targets(args, device)
    active_modes = (
        int(is_semantic_first_enabled(args))
        + int(is_topdown_residual_enabled(args))
        + int(is_late_fusion_enabled(args))
        + int(is_bipath_enabled(args))
        + int(is_iterrefine_enabled(args))
    )
    if active_modes > 1:
        raise ValueError("semantic-first, top-down residual, late fusion, bipath, and iterrefine modes are mutually exclusive.")
    if is_bipath_enabled(args):
        if args.encoder_type != "ridge":
            raise ValueError("bipath_hierarchical currently supports ridge only.")
        if "image" not in targets:
            raise ValueError("bipath_hierarchical currently requires image training to be enabled.")
        bipath_stage_train = getattr(args, "bipath_stage_train", None)
        if bipath_stage_train is None:
            raise ValueError(
                "bipath_hierarchical requires ROI-prepared stage inputs. "
                "Please run it through pipeline_hierarchy.py."
            )
    if is_iterrefine_enabled(args):
        if args.encoder_type != "ridge":
            raise ValueError("iterrefine_text_image currently supports ridge only.")
        iter_stage_train = getattr(args, "iterrefine_stage_train", None)
        if iter_stage_train is None:
            raise ValueError(
                "iterrefine_text_image requires ROI-prepared stage inputs. "
                "Please run it through pipeline_hierarchy.py."
            )
        if "text" not in targets or "image" not in targets:
            raise ValueError("iterrefine_text_image requires both text and image training targets.")
        invalid_iter_targets = set(get_iterrefine_targets(args)) - set(targets.keys())
        if invalid_iter_targets:
            missing = ", ".join(sorted(invalid_iter_targets))
            raise ValueError(f"iterrefine_targets must also be enabled in train_targets. Missing: {missing}")
    if args.encoder_type in {"roi_gnn", "roi_joint_mlp"} and active_modes > 0:
        raise ValueError(
            f"{args.encoder_type} currently supports the base ROI pipeline only; "
            "disable semantic-first/top-down/late fusion/bipath/iterrefine modes."
        )
    semantic_target_name = args.semantic_first_target if is_semantic_first_enabled(args) else None
    semantic_train_pred = None
    if semantic_target_name is not None:
        if semantic_target_name not in targets:
            raise ValueError(
                f"semantic_first_target={semantic_target_name} is not enabled for this run. "
                "Enable the corresponding feature flag or change --semantic_first_target."
            )
        semantic_cfg = targets[semantic_target_name]
        if args.force or not semantic_cfg["weight_path"].exists():
            print(f"Training semantic-first source target {semantic_target_name}...")
            fit_standard_encoder(
                args=args,
                x_train=x_train,
                target_tensor=semantic_cfg["tensor"],
                weight_path=semantic_cfg["weight_path"],
                shape=semantic_cfg["shape"],
                normalize_input=semantic_cfg["normalize_input"],
                device=device,
                consistency_pairs=getattr(args, "ridge_consistency_pairs", None),
                consistency_lambda=args.ridge_consistency_lambda,
            )
        else:
            print(f"Semantic-first source target already exists at {semantic_cfg['weight_path']}")
        semantic_train_pred = predict_with_saved_encoder(
            args,
            semantic_target_name,
            x_train,
            semantic_cfg["shape"],
            normalize_input=semantic_cfg["normalize_input"],
            device=device,
        )
        semantic_train_pred = reduce_semantic_prediction(
            maybe_apply_semantic_normalization(args, semantic_target_name, semantic_train_pred),
            args.semantic_first_reduce,
        )

    downstream_targets = get_semantic_first_downstream_targets(args)
    topdown_targets = get_topdown_residual_downstream_targets(args)
    topdown_source_train = getattr(args, "topdown_residual_source_train", None)
    topdown_semantic_pred = None
    topdown_semantic_target = None
    if topdown_source_train is not None:
        topdown_semantic_target = args.topdown_residual_semantic_target
        if topdown_semantic_target not in targets:
            raise ValueError(
                f"topdown_residual_semantic_target={topdown_semantic_target} is not enabled for this run. "
                "Enable the corresponding feature flag or change the top-down semantic target."
            )
        topdown_semantic_cfg = targets[topdown_semantic_target]
        topdown_semantic_weight_path = get_aux_target_weight_path(args, topdown_semantic_target, "topdown_semantic")
        if args.force or not topdown_semantic_weight_path.exists():
            print(
                f"Training top-down semantic decoder for {topdown_semantic_target} "
                f"from {args.topdown_residual_source_strategy}..."
            )
            fit_standard_encoder(
                args=args,
                x_train=topdown_source_train,
                target_tensor=topdown_semantic_cfg["tensor"],
                weight_path=topdown_semantic_weight_path,
                shape=topdown_semantic_cfg["shape"],
                normalize_input=topdown_semantic_cfg["normalize_input"],
                device=device,
            )
        topdown_semantic_pred = predict_with_saved_encoder(
            args,
            topdown_semantic_target,
            topdown_source_train,
            topdown_semantic_cfg["shape"],
            normalize_input=topdown_semantic_cfg["normalize_input"],
            device=device,
            weight_path_override=topdown_semantic_weight_path,
        )
        topdown_semantic_pred = reduce_semantic_prediction(
            maybe_apply_semantic_normalization(args, topdown_semantic_target, topdown_semantic_pred),
            args.topdown_residual_semantic_reduce,
        )
    latefusion_targets = get_late_fusion_downstream_targets(args)
    latefusion_source_train = getattr(args, "late_fusion_source_train", None)
    latefusion_semantic_pred = None
    latefusion_semantic_target = None
    if latefusion_source_train is not None:
        latefusion_semantic_target = args.late_fusion_semantic_target
        if latefusion_semantic_target not in targets:
            raise ValueError(
                f"late_fusion_semantic_target={latefusion_semantic_target} is not enabled for this run. "
                "Enable the corresponding feature flag or change the late-fusion semantic target."
            )
        latefusion_semantic_cfg = targets[latefusion_semantic_target]
        latefusion_semantic_weight_path = get_aux_target_weight_path(args, latefusion_semantic_target, "latefusion_semantic")
        if args.force or not latefusion_semantic_weight_path.exists():
            print(
                f"Training late-fusion semantic decoder for {latefusion_semantic_target} "
                f"from {args.late_fusion_source_strategy}..."
            )
            fit_standard_encoder(
                args=args,
                x_train=latefusion_source_train,
                target_tensor=latefusion_semantic_cfg["tensor"],
                weight_path=latefusion_semantic_weight_path,
                shape=latefusion_semantic_cfg["shape"],
                normalize_input=latefusion_semantic_cfg["normalize_input"],
                device=device,
            )
        latefusion_semantic_pred = predict_with_saved_encoder(
            args,
            latefusion_semantic_target,
            latefusion_source_train,
            latefusion_semantic_cfg["shape"],
            normalize_input=latefusion_semantic_cfg["normalize_input"],
            device=device,
            weight_path_override=latefusion_semantic_weight_path,
        )
        latefusion_semantic_pred = reduce_semantic_prediction(
            maybe_apply_semantic_normalization(args, latefusion_semantic_target, latefusion_semantic_pred),
            args.late_fusion_reduce,
        )
    for target_name, target_cfg in targets.items():
        if target_name == semantic_target_name:
            continue
        if is_bipath_enabled(args) and target_name == "image":
            expected_bipath = [
                get_aux_target_weight_path(args, "image", "bipath_bu_stage1"),
                get_aux_target_weight_path(args, "image", "bipath_bu_stage2"),
                get_aux_target_weight_path(args, "image", "bupath"),
                get_aux_target_weight_path(args, args.bipath_td_semantic_target, "bipath_td_semantic"),
                get_aux_target_weight_path(args, "image", "bipath_td_stage2"),
                get_aux_target_weight_path(args, "image", "bipath_td_generator"),
                get_aux_target_weight_path(args, "image", "bipath_td_correction"),
            ]
            if not args.force and all(path.exists() for path in expected_bipath):
                print(
                    "Skipping image; found existing staged bipath weights at "
                    f"{args.train_log_dir}"
                )
                continue
            train_bipath_image(args, target_cfg, targets, device)
            continue
        iterrefine_targets = set(get_iterrefine_targets(args))
        if is_iterrefine_enabled(args) and target_name in iterrefine_targets:
            expected_iter = [
                get_aux_target_weight_path(args, target_name, "iterrefine_bu_stage1"),
                get_aux_target_weight_path(args, target_name, "iterrefine_bu_stage2"),
                get_aux_target_weight_path(args, target_name, "iterrefine_bupath"),
                get_aux_target_weight_path(args, target_name, "iterrefine_td_stage2"),
                get_aux_target_weight_path(args, target_name, "iterrefine_tdpath"),
                get_aux_target_weight_path(args, "text", "iterrefine_td_seed"),
            ]
            if "blurry" in targets and "blurry" in iterrefine_targets:
                expected_iter.append(get_aux_target_weight_path(args, "blurry", "iterrefine_bu_seed"))
            if not args.force and all(path.exists() for path in expected_iter):
                print(
                    f"Skipping {target_name}; found existing iterative-refinement weights at "
                    f"{args.train_log_dir}"
                )
                continue
            train_iterrefine_target(args, target_name, target_cfg, targets, device)
            continue
        if not args.force and target_cfg["weight_path"].exists():
            print(f"Skipping {target_name}; found existing weights at {target_cfg['weight_path']}")
            continue
        print(f"Training {args.encoder_type} for {target_name}...")
        target_x_train = x_train
        target_tensor = target_cfg["tensor"]
        if semantic_train_pred is not None and target_name in downstream_targets:
            target_x_train = concatenate_feature_inputs(x_train, semantic_train_pred)
            print(
                f"Semantic-first augmentation enabled for {target_name}: "
                f"source={semantic_target_name}, augmented_dim={target_x_train.shape[1]}"
            )
        elif topdown_semantic_pred is not None and target_name in topdown_targets:
            base_weight_path = get_aux_target_weight_path(args, target_name, "topdown_base")
            if args.force or not base_weight_path.exists():
                print(f"Training top-down base decoder for {target_name} from all ROIs...")
                fit_standard_encoder(
                    args=args,
                    x_train=x_train,
                    target_tensor=target_cfg["tensor"],
                    weight_path=base_weight_path,
                    shape=target_cfg["shape"],
                    normalize_input=target_cfg["normalize_input"],
                    device=device,
                )
            base_pred = predict_with_saved_encoder(
                args,
                target_name,
                x_train,
                target_cfg["shape"],
                normalize_input=target_cfg["normalize_input"],
                device=device,
                weight_path_override=base_weight_path,
            )
            target_x_train = concatenate_feature_inputs(x_train, topdown_semantic_pred)
            target_tensor = target_cfg["tensor"] - base_pred
            print(
                f"Top-down residual enabled for {target_name}: "
                f"source={args.topdown_residual_source_strategy}->{topdown_semantic_target}, "
                f"augmented_dim={target_x_train.shape[1]}"
            )
        elif latefusion_semantic_pred is not None and target_name in latefusion_targets:
            sembranch_weight_path = get_aux_target_weight_path(args, target_name, "latefusion_sembranch")
            target_x_train = concatenate_feature_inputs(latefusion_source_train, latefusion_semantic_pred)
            print(
                f"Late fusion semantic branch enabled for {target_name}: "
                f"source={args.late_fusion_source_strategy}->{latefusion_semantic_target}, "
                f"augmented_dim={target_x_train.shape[1]}"
            )
            # First train the standard base decoder on the original input path.
            fit_standard_encoder(
                args=args,
                x_train=x_train,
                target_tensor=target_cfg["tensor"],
                weight_path=target_cfg["weight_path"],
                shape=target_cfg["shape"],
                normalize_input=target_cfg["normalize_input"],
                device=device,
                consistency_pairs=getattr(args, "ridge_consistency_pairs", None),
                consistency_lambda=args.ridge_consistency_lambda,
            )
            fit_standard_encoder(
                args=args,
                x_train=target_x_train,
                target_tensor=target_cfg["tensor"],
                weight_path=sembranch_weight_path,
                shape=target_cfg["shape"],
                normalize_input=target_cfg["normalize_input"],
                device=device,
            )
            continue
        fit_standard_encoder(
            args=args,
            x_train=target_x_train,
            target_tensor=target_tensor,
            weight_path=target_cfg["weight_path"],
            shape=target_cfg["shape"],
            normalize_input=target_cfg["normalize_input"],
            device=device,
            consistency_pairs=getattr(args, "ridge_consistency_pairs", None),
            consistency_lambda=args.ridge_consistency_lambda,
        )
    elapsed = time.strftime("%H:%M:%S", time.gmtime(time.time() - start_time))
    print(f"Elapsed training time for {args.checkpoint_name}: {elapsed}")


def load_inference_inputs(args):
    if args.mode == "synthetic":
        voxels, all_images = utils.load_nsd_synthetic(subject=args.subj, average=False, nest=True, data_root=args.imagery_data_path)
        return voxels, all_images

    if args.mode == "shared1000":
        _, _, x_test, test_nsd_ids = utils.load_nsd(subject=args.subj, data_path=args.data_path)
        voxels = torch.mean(x_test, dim=1, keepdim=True)
        with h5py.File(f"{args.data_path}/coco_images_224_float16.hdf5", "r") as f:
            images = f["images"]
            all_images = torch.zeros((len(test_nsd_ids), 3, 224, 224))
            for i, idx in enumerate(test_nsd_ids):
                all_images[i] = torch.from_numpy(images[idx])
        return voxels, all_images

    voxels, all_images = utils.load_nsd_mental_imagery(
        subject=args.subj,
        mode=args.mode,
        stimtype="all",
        average=True,
        nest=False,
        num_reps=args.num_trial_reps,
        data_root=args.imagery_data_path,
    )
    return voxels, all_images


def load_normalization_targets(args):
    if not args.normalize_preds:
        return {}

    suffix = get_suffix(args)
    embedding_dir = get_train_embedding_dir(args)
    text_embedding_variant = get_text_embedding_variant(args.caption_type)
    norm_targets = {
        "image": torch.load(embedding_dir / f"{IMAGE_EMBEDDING_VARIANT}_image_embeddings_train_{suffix}.pt"),
    }
    if args.dual_guidance:
        norm_targets["text"] = torch.load(embedding_dir / f"{text_embedding_variant}_text_embeddings_train_{suffix}.pt")
    if args.blurry_recon:
        norm_targets["blurry"] = torch.load(embedding_dir / f"{LATENT_EMBEDDING_VARIANT}_latent_embeddings_train_{suffix}.pt")
    if args.retrieval:
        norm_targets["retrieval"] = torch.load(embedding_dir / f"{RETRIEVAL_EMBEDDING_VARIANT}_retrieval_embeddings_train_{suffix}.pt")
    if args.prompt_recon:
        norm_targets["prompt"] = torch.load(embedding_dir / f"{PROMPT_EMBEDDING_VARIANT}_prompt_embeddings_train_{suffix}.pt")
    return norm_targets


def predict_with_saved_ridge(weight_path, voxels, shape, alpha, normalize_input=False):
    with open(weight_path, "rb") as f:
        data = pickle.load(f)
    model = Ridge(alpha=alpha, max_iter=50000, random_state=42)
    model.coef_ = data["coef"]
    model.intercept_ = data["intercept"]
    x = voxels
    if normalize_input:
        x = torch.nn.functional.normalize(x, p=2, dim=1)
    preds = model.predict(x)
    return torch.from_numpy(preds.reshape(len(voxels), *shape))


def predict_with_saved_rrr(weight_path, voxels, shape, alpha, normalize_input=False):
    with open(weight_path, "rb") as f:
        data = pickle.load(f)
    model = Ridge(alpha=alpha, max_iter=50000, random_state=42)
    model.coef_ = data["coef"]
    model.intercept_ = data["intercept"]
    x = voxels
    if normalize_input:
        x = torch.nn.functional.normalize(x, p=2, dim=1)
    z_pred = model.predict(x)
    preds = z_pred @ data["components"] + data["target_mean"]
    return torch.from_numpy(preds.reshape(len(voxels), *shape))


def predict_with_saved_mlp(weight_path, voxels, device, batch_size):
    data = torch.load(weight_path, map_location=device)
    model = VoxelMLP(
        input_dim=data["input_dim"],
        output_dim=data["output_dim"],
        hidden_dim=data["hidden_dim"],
        num_layers=data["num_layers"],
        dropout=data["dropout"],
    ).to(device)
    model.load_state_dict(data["state_dict"])
    model.eval()

    x = torch.as_tensor(voxels, dtype=torch.float32)
    x = maybe_normalize_inputs(x, data.get("normalize_input", False))
    x = standardize_tensor(x, data["x_mean"], data["x_std"])
    outputs = []
    batch_size = min(batch_size, len(x))
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch_x = x[start:start + batch_size].to(device)
            outputs.append(model(batch_x).cpu())
    preds = torch.cat(outputs, dim=0)
    y_std = data["y_std"].to(device=preds.device, dtype=preds.dtype)
    y_mean = data["y_mean"].to(device=preds.device, dtype=preds.dtype)
    preds = preds * y_std + y_mean
    return preds.reshape(len(x), *tuple(data["shape"]))


def predict_with_saved_roi_graph(weight_path, graph_inputs, device, batch_size):
    if graph_inputs is None:
        raise ValueError("roi_gnn requires ROI-prepared hierarchical inputs. Please run it through pipeline_hierarchy.py.")
    data = torch.load(weight_path, map_location=device)
    model = ROIHierarchyGNN(
        early_dim=data["early_dim"],
        mid_dim=data["mid_dim"],
        high_dim=data["high_dim"],
        output_dim=data["output_dim"],
        hidden_dim=data["hidden_dim"],
        dropout=data["dropout"],
    ).to(device)
    model.load_state_dict(data["state_dict"])
    model.eval()

    early = torch.as_tensor(graph_inputs["early"], dtype=torch.float32)
    mid = torch.as_tensor(graph_inputs["mid"], dtype=torch.float32)
    high = torch.as_tensor(graph_inputs["high"], dtype=torch.float32)
    if data.get("normalize_input", False):
        early = maybe_normalize_inputs(early, True)
        mid = maybe_normalize_inputs(mid, True)
        high = maybe_normalize_inputs(high, True)

    early = standardize_tensor(early, data["early_mean"], data["early_std"])
    mid = standardize_tensor(mid, data["mid_mean"], data["mid_std"])
    high = standardize_tensor(high, data["high_mean"], data["high_std"])

    outputs = []
    batch_size = min(batch_size, len(early))
    with torch.no_grad():
        for start in range(0, len(early), batch_size):
            end = start + batch_size
            outputs.append(
                model(
                    early[start:end].to(device),
                    mid[start:end].to(device),
                    high[start:end].to(device),
                ).cpu()
            )
    preds = torch.cat(outputs, dim=0)
    y_std = data["y_std"].to(device=preds.device, dtype=preds.dtype)
    y_mean = data["y_mean"].to(device=preds.device, dtype=preds.dtype)
    preds = preds * y_std + y_mean
    return preds.reshape(len(early), *tuple(data["shape"]))


def predict_with_saved_roi_joint_mlp(weight_path, joint_inputs, device, batch_size):
    if joint_inputs is None:
        raise ValueError("roi_joint_mlp requires ROI-prepared hierarchical inputs. Please run it through pipeline_hierarchy.py.")
    data = torch.load(weight_path, map_location=device)
    model = ROIJointGateMLP(
        early_dim=data["early_dim"],
        mid_dim=data["mid_dim"],
        high_dim=data["high_dim"],
        output_dim=data["output_dim"],
        hidden_dim=data["hidden_dim"],
        dropout=data["dropout"],
    ).to(device)
    model.load_state_dict(data["state_dict"])
    model.eval()

    early = torch.as_tensor(joint_inputs["early"], dtype=torch.float32)
    mid = torch.as_tensor(joint_inputs["mid"], dtype=torch.float32)
    high = torch.as_tensor(joint_inputs["high"], dtype=torch.float32)
    if data.get("normalize_input", False):
        early = maybe_normalize_inputs(early, True)
        mid = maybe_normalize_inputs(mid, True)
        high = maybe_normalize_inputs(high, True)

    early = standardize_tensor(early, data["early_mean"], data["early_std"])
    mid = standardize_tensor(mid, data["mid_mean"], data["mid_std"])
    high = standardize_tensor(high, data["high_mean"], data["high_std"])

    outputs = []
    gate_outputs = []
    batch_size = min(batch_size, len(early))
    with torch.no_grad():
        for start in range(0, len(early), batch_size):
            end = start + batch_size
            preds, gates = model(
                early[start:end].to(device),
                mid[start:end].to(device),
                high[start:end].to(device),
                gate_temperature=data.get("gate_temperature", 1.0),
                gate_min=data.get("gate_min", 0.5),
                gate_max=data.get("gate_max", 1.5),
            )
            outputs.append(preds.cpu())
            gate_outputs.append(gates.cpu())
    preds = torch.cat(outputs, dim=0)
    gates = torch.cat(gate_outputs, dim=0)
    y_std = data["y_std"].to(device=preds.device, dtype=preds.dtype)
    y_mean = data["y_mean"].to(device=preds.device, dtype=preds.dtype)
    preds = preds * y_std + y_mean
    return preds.reshape(len(early), *tuple(data["shape"])), gates


def normalize_prediction(pred, target):
    std_pred = (pred - torch.mean(pred, axis=0)) / (torch.std(pred, axis=0) + 1e-6)
    return std_pred * torch.std(target, axis=0) + torch.mean(target, axis=0)


def normalize_prompt_prediction(pred_git_text, git_text_train):
    for sequence in range(GIT_SEQ_DIM):
        std_pred = (pred_git_text[:, sequence] - torch.mean(pred_git_text[:, sequence], axis=0)) / (
            torch.std(pred_git_text[:, sequence], axis=0) + 1e-6
        )
        pred_git_text[:, sequence] = std_pred * torch.std(git_text_train[:, sequence], axis=0) + torch.mean(
            git_text_train[:, sequence],
            axis=0,
        )
    return pred_git_text


def predict_with_saved_encoder(args, target_name, voxels, shape, normalize_input, device, weight_path_override=None):
    weight_path = weight_path_override or get_target_weight_path(args, target_name)
    if args.encoder_type == "ridge":
        return predict_with_saved_ridge(
            weight_path,
            voxels,
            shape,
            args.weight_decay,
            normalize_input=normalize_input,
        )
    if args.encoder_type == "rrr":
        return predict_with_saved_rrr(
            weight_path,
            voxels,
            shape,
            args.weight_decay,
            normalize_input=normalize_input,
        )
    if args.encoder_type == "roi_gnn":
        return predict_with_saved_roi_graph(
            weight_path,
            getattr(args, "roi_graph_infer_inputs", None),
            device=device,
            batch_size=args.mlp_batch_size,
        )
    if args.encoder_type == "roi_joint_mlp":
        pred, gates = predict_with_saved_roi_joint_mlp(
            weight_path,
            getattr(args, "roi_joint_infer_inputs", None),
            device=device,
            batch_size=args.mlp_batch_size,
        )
        if target_name == "image":
            args.learned_roi_gate_scores = {
                "early": gates[:, 0].cpu().numpy(),
                "mid": gates[:, 1].cpu().numpy(),
                "high": gates[:, 2].cpu().numpy(),
            }
        return pred
    return predict_with_saved_mlp(
        weight_path,
        voxels,
        device=device,
        batch_size=args.mlp_batch_size,
    )


def save_raw_outputs(args, pred_outputs):
    if not args.save_raw:
        return None
    raw_root = Path(args.raw_path) / args.mode / args.model_name / f"subject{args.subj}"
    raw_root.mkdir(parents=True, exist_ok=True)
    torch.save(pred_outputs["image"], raw_root / f"{IMAGE_EMBEDDING_VARIANT}_image_voxels.pt")
    if "text" in pred_outputs:
        torch.save(pred_outputs["text"], raw_root / f"{get_text_embedding_variant(args.caption_type)}_text_voxels.pt")
    if "blurry" in pred_outputs:
        torch.save(pred_outputs["blurry"], raw_root / f"{LATENT_EMBEDDING_VARIANT}_latent_voxels.pt")
    if "retrieval" in pred_outputs:
        torch.save(pred_outputs["retrieval"], raw_root / f"{RETRIEVAL_EMBEDDING_VARIANT}_retrieval_voxels.pt")
    roi_gate_scores = getattr(args, "learned_roi_gate_scores", None)
    if roi_gate_scores is not None:
        score_path = raw_root / "roi_gate_scores.tsv"
        with open(score_path, "w") as f:
            f.write("index\tearly\tmid\thigh\tdominant_level\n")
            for idx in range(len(roi_gate_scores["early"])):
                early = float(roi_gate_scores["early"][idx])
                mid = float(roi_gate_scores["mid"][idx])
                high = float(roi_gate_scores["high"][idx])
                dominant = max(
                    [("early", early), ("mid", mid), ("high", high)],
                    key=lambda item: item[1],
                )[0]
                f.write(f"{idx}\t{early:.6f}\t{mid:.6f}\t{high:.6f}\t{dominant}\n")
    return raw_root


def generate_predicted_captions(args, pred_git_text, device):
    if not args.prompt_recon:
        return None

    from transformers import AutoProcessor

    all_predcaptions = []
    processor = AutoProcessor.from_pretrained("microsoft/git-large-coco")
    git_text_model = GitForCausalLMClipEmb.from_pretrained("microsoft/git-large-coco")
    git_text_model.to(device)
    git_text_model.eval().requires_grad_(False)

    for pred_text in tqdm(pred_git_text, desc="Generating predicted captions"):
        pred_embedding = pred_text.to(device).to(torch.float32).unsqueeze(0)
        generated_ids = git_text_model.generate(pixel_values=pred_embedding, max_length=args.prompt_caption_max_length)
        generated_caption = processor.batch_decode(generated_ids, skip_special_tokens=True)
        all_predcaptions.extend(generated_caption)

    all_predcaptions = np.array(all_predcaptions, dtype=object)
    torch.save(all_predcaptions, args.eval_dir / f"{args.model_name}_all_predcaptions_{args.mode}.pt")
    return all_predcaptions


def reconstruct_single_sample(args, reconstructor, vdvae, pred_outputs, idx):
    clip_voxels = pred_outputs["image"][idx]
    clip_text_voxels = pred_outputs.get("text")
    clip_text_voxels = clip_text_voxels[idx] if clip_text_voxels is not None else None
    gate_control = get_generation_controls_for_index(args, idx) if getattr(args, "use_generation_gate", False) else None

    blurred_image = None
    blurry_tensor = None
    if "blurry" in pred_outputs:
        latent_voxels = pred_outputs["blurry"][idx].unsqueeze(0)
        blurred_image = vdvae.reconstruct(latents=latent_voxels)
        if args.filter_sharpness:
            blurred_image = ImageEnhance.Sharpness(blurred_image).enhance(20)
        if args.filter_contrast:
            blurred_image = ImageEnhance.Contrast(blurred_image).enhance(1.5)
        blurry_tensor = transforms.ToTensor()(blurred_image).cpu()

    def blend_init_images(draft_image, structure_image, alpha):
        if structure_image is None:
            return draft_image
        alpha = float(min(max(alpha, 0.0), 1.0))
        if not isinstance(draft_image, Image.Image):
            draft_image = transforms.ToPILImage()(draft_image.squeeze(0).cpu())
        draft_image = draft_image.convert("RGB")
        structure_image = structure_image.convert("RGB")
        if draft_image.size != structure_image.size:
            structure_image = structure_image.resize(draft_image.size, Image.BICUBIC)
        # Inject only a softened low-frequency luminance scaffold from blurry recon,
        # which is gentler than direct RGB blending and avoids copying spurious texture.
        structure_luma = structure_image.convert("L").filter(ImageFilter.GaussianBlur(radius=6))
        draft_h, draft_s, draft_v = draft_image.convert("HSV").split()
        blended_v = Image.blend(draft_v, structure_luma, alpha)
        return Image.merge("HSV", (draft_h, draft_s, blended_v)).convert("RGB")

    def reconstruct_with_optional_twopass(n_samples):
        if gate_control is not None:
            return reconstructor.reconstruct(
                image=blurred_image,
                c_i=clip_voxels,
                c_t=clip_text_voxels,
                n_samples=n_samples,
                textstrength=gate_control["text_strength"],
                image_condition_scale=gate_control["image_strength"],
                text_condition_scale=gate_control["text_strength"],
                strength=gate_control["stage_c_strength"],
                structure_strength=gate_control["structure_strength"],
            )
        if args.twopass_semantic_structure and clip_text_voxels is not None and blurred_image is not None:
            topdown_recon = reconstructor.reconstruct(
                image=blurred_image,
                c_i=clip_voxels,
                c_t=clip_text_voxels,
                n_samples=n_samples,
                textstrength=args.twopass_td_textstrength,
                strength=args.twopass_td_strength,
            )
            init_images = [
                blend_init_images(sample, blurred_image, args.twopass_blur_mix)
                for sample in topdown_recon
            ]
            return reconstructor.reconstruct(
                image=init_images,
                c_i=clip_voxels,
                c_t=clip_text_voxels,
                n_samples=n_samples,
                textstrength=args.twopass_bu_textstrength,
                strength=args.twopass_bu_strength,
            )
        return reconstructor.reconstruct(
            image=blurred_image,
            c_i=clip_voxels,
            c_t=clip_text_voxels,
            n_samples=n_samples,
            textstrength=args.textstrength,
            strength=args.strength,
        )

    def reconstruct_with_adaptive_tradeoff(n_samples):
        if gate_control is not None:
            return reconstruct_with_optional_twopass(n_samples)
        candidate_batches = []
        profiles = [
            ("semantic-heavy", args.adaptive_sem_textstrength, args.adaptive_sem_strength),
            ("balanced", args.adaptive_bal_textstrength, args.adaptive_bal_strength),
            ("blurry-heavy", args.adaptive_blu_textstrength, args.adaptive_blu_strength),
        ]
        for _, textstrength, strength in profiles:
            candidate_batches.append(
                reconstructor.reconstruct(
                    image=blurred_image,
                    c_i=clip_voxels,
                    c_t=clip_text_voxels,
                    n_samples=n_samples,
                    textstrength=textstrength,
                    strength=strength,
                )
            )
        return torch.vstack(candidate_batches)

    if args.num_images_per_sample == 1:
        if args.adaptive_tradeoff_inference and blurred_image is not None:
            samples = reconstruct_with_adaptive_tradeoff(args.gen_rep)
        else:
            samples = reconstruct_with_optional_twopass(args.gen_rep)
        return samples.cpu(), blurry_tensor, None, gate_control

    retrieval_voxels = pred_outputs["retrieval"][idx].unsqueeze(0) if "retrieval" in pred_outputs else clip_voxels
    samples_multi = []
    remaining = args.num_images_per_sample
    while remaining > 0:
        current_n = min(8, remaining)
        if args.adaptive_tradeoff_inference and blurred_image is not None:
            samples_multi.append(reconstruct_with_adaptive_tradeoff(current_n))
        else:
            samples_multi.append(reconstruct_with_optional_twopass(current_n))
        remaining -= current_n
    samples_multi = torch.vstack(samples_multi)
    best = utils.pick_best_recon(samples_multi, retrieval_voxels, reconstructor, hidden=args.retrieval).unsqueeze(0)
    return best.cpu(), blurry_tensor, samples_multi.cpu(), gate_control


def save_sample_raw_outputs(
    raw_root,
    idx,
    rep_idx,
    all_images,
    sample,
    blurry_tensor,
    sample_pool,
    clip_voxels,
    clip_text_voxels,
    predicted_caption,
    roi_gate_summary=None,
):
    sample_dir = raw_root / str(idx)
    sample_dir.mkdir(parents=True, exist_ok=True)
    transforms.ToPILImage()(sample[0]).save(sample_dir / f"{rep_idx}.png")
    if rep_idx == 0:
        transforms.ToPILImage()(all_images[idx]).save(sample_dir / "ground_truth.png")
        if blurry_tensor is not None:
            transforms.ToPILImage()(blurry_tensor).save(sample_dir / "low_level.png")
        torch.save(clip_voxels, sample_dir / "clip_image_voxels.pt")
        if clip_text_voxels is not None:
            torch.save(clip_text_voxels, sample_dir / "clip_text_voxels.pt")
        if predicted_caption is not None:
            with open(sample_dir / "predicted_caption.txt", "w") as f:
                f.write(predicted_caption)
        if roi_gate_summary is not None:
            with open(sample_dir / "roi_gate_summary.txt", "w") as f:
                f.write(roi_gate_summary)
        if sample_pool is not None:
            retrieval_dir = sample_dir / "retrieval_images"
            retrieval_dir.mkdir(exist_ok=True)
            for pool_idx, image in enumerate(sample_pool):
                transforms.ToPILImage()(image).save(retrieval_dir / f"{pool_idx}.png")


def run_inference(args, device):
    if maybe_skip_inference(args):
        return

    if getattr(args, "use_generation_gate", False) and (
        getattr(args, "twopass_semantic_structure", False) or getattr(args, "adaptive_tradeoff_inference", False)
    ):
        raise ValueError("use_generation_gate currently supports the standard single-pass reconstruction path only.")

    voxels, all_images = load_inference_inputs(args)
    voxels_2d = voxels[:, 0] if voxels.ndim == 3 else voxels

    active_modes = (
        int(is_semantic_first_enabled(args))
        + int(is_topdown_residual_enabled(args))
        + int(is_late_fusion_enabled(args))
        + int(is_bipath_enabled(args))
        + int(is_iterrefine_enabled(args))
    )
    if active_modes > 1:
        raise ValueError("semantic-first, top-down residual, late fusion, bipath, and iterrefine modes are mutually exclusive.")
    if is_bipath_enabled(args):
        if args.encoder_type != "ridge":
            raise ValueError("bipath_hierarchical currently supports ridge only.")
        bipath_stage_infer = getattr(args, "bipath_stage_infer", None)
        if bipath_stage_infer is None:
            raise ValueError(
                "bipath_hierarchical requires ROI-prepared stage inputs. "
                "Please run it through pipeline_hierarchy.py."
            )
    if is_iterrefine_enabled(args):
        if args.encoder_type != "ridge":
            raise ValueError("iterrefine_text_image currently supports ridge only.")
        iter_stage_infer = getattr(args, "iterrefine_stage_infer", None)
        if iter_stage_infer is None:
            raise ValueError(
                "iterrefine_text_image requires ROI-prepared stage inputs. "
                "Please run it through pipeline_hierarchy.py."
            )
    if args.encoder_type == "roi_gnn" and active_modes > 0:
        raise ValueError("roi_gnn currently supports the base ROI pipeline only; disable semantic-first/top-down/late fusion/bipath/iterrefine modes.")
    pred_outputs = {}
    semantic_target_name = args.semantic_first_target if is_semantic_first_enabled(args) else None
    semantic_pred = None
    if semantic_target_name is not None:
        pred_outputs[semantic_target_name] = predict_target_from_voxels(args, semantic_target_name, voxels_2d, device)
        semantic_pred = reduce_semantic_prediction(
            maybe_apply_semantic_normalization(args, semantic_target_name, pred_outputs[semantic_target_name]),
            args.semantic_first_reduce,
        )
    topdown_targets = get_topdown_residual_downstream_targets(args)
    topdown_source_infer = getattr(args, "topdown_residual_source_infer", None)
    topdown_semantic_target = None
    topdown_semantic_pred = None
    if topdown_source_infer is not None:
        topdown_semantic_target = args.topdown_residual_semantic_target
        shape, normalize_input = get_target_prediction_spec(topdown_semantic_target)
        topdown_semantic_weight_path = get_aux_target_weight_path(args, topdown_semantic_target, "topdown_semantic")
        topdown_semantic_full = predict_with_saved_encoder(
            args,
            topdown_semantic_target,
            topdown_source_infer,
            shape,
            normalize_input=normalize_input,
            device=device,
            weight_path_override=topdown_semantic_weight_path,
        )
        pred_outputs[topdown_semantic_target] = maybe_apply_semantic_normalization(
            args,
            topdown_semantic_target,
            topdown_semantic_full,
        )
        topdown_semantic_pred = reduce_semantic_prediction(
            pred_outputs[topdown_semantic_target],
            args.topdown_residual_semantic_reduce,
        )
    latefusion_targets = get_late_fusion_downstream_targets(args)
    latefusion_source_infer = getattr(args, "late_fusion_source_infer", None)
    latefusion_semantic_target = None
    latefusion_semantic_pred = None
    if latefusion_source_infer is not None:
        latefusion_semantic_target = args.late_fusion_semantic_target
        shape, normalize_input = get_target_prediction_spec(latefusion_semantic_target)
        latefusion_semantic_weight_path = get_aux_target_weight_path(args, latefusion_semantic_target, "latefusion_semantic")
        latefusion_semantic_full = predict_with_saved_encoder(
            args,
            latefusion_semantic_target,
            latefusion_source_infer,
            shape,
            normalize_input=normalize_input,
            device=device,
            weight_path_override=latefusion_semantic_weight_path,
        )
        pred_outputs[latefusion_semantic_target] = maybe_apply_semantic_normalization(
            args,
            latefusion_semantic_target,
            latefusion_semantic_full,
        )
        latefusion_semantic_pred = reduce_semantic_prediction(
            pred_outputs[latefusion_semantic_target],
            args.late_fusion_reduce,
        )

    enabled_targets = ["image"]
    if args.dual_guidance:
        enabled_targets.append("text")
    if args.prompt_recon:
        enabled_targets.append("prompt")
    if args.blurry_recon:
        enabled_targets.append("blurry")
    if args.retrieval:
        enabled_targets.append("retrieval")

    iterrefine_targets = set(get_iterrefine_targets(args))
    for target_name in enabled_targets:
        if target_name in pred_outputs:
            continue
        target_voxels = voxels_2d
        if semantic_pred is not None and target_name in get_semantic_first_downstream_targets(args):
            target_voxels = concatenate_feature_inputs(voxels_2d, semantic_pred)
            print(
                f"Semantic-first inference enabled for {target_name}: "
                f"source={semantic_target_name}, augmented_dim={target_voxels.shape[1]}"
            )
            pred_outputs[target_name] = predict_target_from_voxels(args, target_name, target_voxels, device)
        elif topdown_semantic_pred is not None and target_name in topdown_targets:
            base_weight_path = get_aux_target_weight_path(args, target_name, "topdown_base")
            shape, normalize_input = get_target_prediction_spec(target_name)
            base_pred = predict_with_saved_encoder(
                args,
                target_name,
                voxels_2d,
                shape,
                normalize_input=normalize_input,
                device=device,
                weight_path_override=base_weight_path,
            )
            target_voxels = concatenate_feature_inputs(voxels_2d, topdown_semantic_pred)
            residual_pred = predict_target_from_voxels(args, target_name, target_voxels, device)
            pred_outputs[target_name] = base_pred + residual_pred
            print(
                f"Top-down residual inference enabled for {target_name}: "
                f"source={args.topdown_residual_source_strategy}->{topdown_semantic_target}, "
                f"augmented_dim={target_voxels.shape[1]}"
            )
        elif latefusion_semantic_pred is not None and target_name in latefusion_targets:
            shape, normalize_input = get_target_prediction_spec(target_name)
            image_base = predict_with_saved_encoder(
                args,
                target_name,
                voxels_2d,
                shape,
                normalize_input=normalize_input,
                device=device,
            )
            sembranch_weight_path = get_aux_target_weight_path(args, target_name, "latefusion_sembranch")
            sem_voxels = concatenate_feature_inputs(latefusion_source_infer, latefusion_semantic_pred)
            image_sem = predict_with_saved_encoder(
                args,
                target_name,
                sem_voxels,
                shape,
                normalize_input=normalize_input,
                device=device,
                weight_path_override=sembranch_weight_path,
            )
            pred_outputs[target_name] = args.late_fusion_alpha * image_base + args.late_fusion_beta * image_sem
            print(
                f"Late fusion enabled for {target_name}: "
                f"source={args.late_fusion_source_strategy}->{latefusion_semantic_target}, "
                f"alpha={args.late_fusion_alpha}, beta={args.late_fusion_beta}"
            )
        elif is_bipath_enabled(args) and target_name == "image":
            pred_outputs[target_name] = predict_bipath_image(args, device)
        elif is_iterrefine_enabled(args) and target_name in iterrefine_targets:
            pred_outputs[target_name] = predict_iterrefine_target(args, target_name, device)
        else:
            pred_outputs[target_name] = predict_target_from_voxels(args, target_name, target_voxels, device)

    if args.encoder_type in {"ridge", "rrr"}:
        norm_targets = load_normalization_targets(args)
        if args.normalize_preds:
            for target_name in list(pred_outputs.keys()):
                if target_name == semantic_target_name:
                    continue
                if target_name in norm_targets:
                    pred_outputs[target_name] = normalize_pred_for_target(pred_outputs[target_name], target_name, norm_targets)
    elif "retrieval" in pred_outputs:
        pred_outputs["retrieval"] = torch.nn.functional.normalize(pred_outputs["retrieval"], p=2, dim=2)

    dual_path_conditioner = load_dual_path_conditioner_for_inference(args, device)
    if dual_path_conditioner is not None:
        pred_outputs = apply_dual_path_conditioner(pred_outputs, dual_path_conditioner, device)
        print(f"Applied dual-path conditioner from {args.dual_path_checkpoint}")

    predicted_captions = generate_predicted_captions(args, pred_outputs["prompt"], device) if "prompt" in pred_outputs else None
    raw_root = save_raw_outputs(args, pred_outputs)
    roi_gate_scores = getattr(args, "learned_roi_gate_scores", None)

    reconstructor = SC_Reconstructor(compile_models=args.compile_models, device=device, cache_dir=args.cache_dir)
    stage_c_block_adapter, stage_b_block_adapter = load_block_dual_path_adapters_for_inference(args, device)
    if stage_c_block_adapter is not None or stage_b_block_adapter is not None:
        reconstructor.set_dual_path_adapters(stage_c_adapter=stage_c_block_adapter, stage_b_adapter=stage_b_block_adapter)
        print(f"Applied block-level dual-path adapters from {args.block_dual_path_checkpoint}")
    vdvae = VDVAE(device=device, cache_dir=args.cache_dir) if args.blurry_recon else None

    final_recons = None
    final_blurryrecons = None

    if args.num_images_per_sample == 1:
        for idx in tqdm(range(voxels_2d.shape[0]), desc="Reconstructing samples"):
            sample, blurry_tensor, _, gate_control = reconstruct_single_sample(args, reconstructor, vdvae, pred_outputs, idx)
            if raw_root is not None:
                clip_text_voxels = pred_outputs.get("text")
                roi_gate_summary = None
                generation_gate_summary = format_generation_gate_summary(gate_control)
                if roi_gate_scores is not None:
                    roi_gate_summary = (
                        "learned ROI gate summary\n"
                        f"early\t{float(roi_gate_scores['early'][idx]):.6f}\n"
                        f"mid\t{float(roi_gate_scores['mid'][idx]):.6f}\n"
                        f"high\t{float(roi_gate_scores['high'][idx]):.6f}\n"
                        f"dominant_level\t"
                        f"{max([('early', float(roi_gate_scores['early'][idx])), ('mid', float(roi_gate_scores['mid'][idx])), ('high', float(roi_gate_scores['high'][idx]))], key=lambda item: item[1])[0]}\n"
                    )
                summary_text = roi_gate_summary
                if generation_gate_summary is not None:
                    summary_text = generation_gate_summary if summary_text is None else summary_text + "\n" + generation_gate_summary
                save_sample_raw_outputs(
                    raw_root,
                    idx,
                    0,
                    all_images,
                    sample[:1],
                    blurry_tensor,
                    None,
                    pred_outputs["image"][idx],
                    clip_text_voxels[idx] if clip_text_voxels is not None else None,
                    predicted_captions[idx] if predicted_captions is not None else None,
                    summary_text,
                )
                for rep in range(sample.shape[0]):
                    transforms.ToPILImage()(sample[rep]).save(raw_root / str(idx) / f"{rep}.png")
            final_recons = sample.unsqueeze(0) if final_recons is None else torch.cat((final_recons, sample.unsqueeze(0)), dim=0)
            if blurry_tensor is not None:
                blurry_stack = blurry_tensor.unsqueeze(0)
                final_blurryrecons = blurry_stack if final_blurryrecons is None else torch.vstack((final_blurryrecons, blurry_stack))
    else:
        for rep in tqdm(range(args.gen_rep), desc="Reconstruction repetitions"):
            utils.seed_everything(random.randint(0, 10_000_000))
            all_recons = None
            all_blurryrecons = None
            for idx in tqdm(range(voxels_2d.shape[0]), desc="Sample loop", leave=False):
                sample, blurry_tensor, sample_pool, gate_control = reconstruct_single_sample(args, reconstructor, vdvae, pred_outputs, idx)
                all_recons = sample if all_recons is None else torch.vstack((all_recons, sample))
                if blurry_tensor is not None:
                    blurry_stack = blurry_tensor.unsqueeze(0)
                    all_blurryrecons = blurry_stack if all_blurryrecons is None else torch.vstack((all_blurryrecons, blurry_stack))
                if raw_root is not None:
                    clip_text_voxels = pred_outputs.get("text")
                    roi_gate_summary = None
                    generation_gate_summary = format_generation_gate_summary(gate_control)
                    if roi_gate_scores is not None:
                        roi_gate_summary = (
                            "learned ROI gate summary\n"
                            f"early\t{float(roi_gate_scores['early'][idx]):.6f}\n"
                            f"mid\t{float(roi_gate_scores['mid'][idx]):.6f}\n"
                            f"high\t{float(roi_gate_scores['high'][idx]):.6f}\n"
                            f"dominant_level\t"
                            f"{max([('early', float(roi_gate_scores['early'][idx])), ('mid', float(roi_gate_scores['mid'][idx])), ('high', float(roi_gate_scores['high'][idx]))], key=lambda item: item[1])[0]}\n"
                        )
                    summary_text = roi_gate_summary
                    if generation_gate_summary is not None:
                        summary_text = generation_gate_summary if summary_text is None else summary_text + "\n" + generation_gate_summary
                    save_sample_raw_outputs(
                        raw_root,
                        idx,
                        rep,
                        all_images,
                        sample,
                        blurry_tensor,
                        sample_pool if rep == 0 else None,
                        pred_outputs["image"][idx],
                        clip_text_voxels[idx] if clip_text_voxels is not None else None,
                        predicted_captions[idx] if predicted_captions is not None else None,
                        summary_text,
                    )

            final_recons = all_recons.unsqueeze(1) if final_recons is None else torch.cat((final_recons, all_recons.unsqueeze(1)), dim=1)
            if all_blurryrecons is not None:
                blurry_rep = all_blurryrecons.unsqueeze(1)
                final_blurryrecons = blurry_rep if final_blurryrecons is None else torch.cat((final_blurryrecons, blurry_rep), dim=1)

    if final_blurryrecons is not None:
        torch.save(final_blurryrecons, args.eval_dir / f"{args.model_name}_all_blurryrecons_{args.mode}.pt")
    torch.save(final_recons, args.eval_dir / f"{args.model_name}_all_recons_{args.mode}.pt")
    print(f"Saved inference outputs to {args.eval_dir}")


def load_eval_data(args, device):
    if args.mode == "synthetic":
        all_images = torch.zeros((284, 3, 714, 1360))
        all_images[:220] = torch.load(f"{args.imagery_data_path}/nsddata_stimuli/stimuli/nsdsynthetic/nsd_synthetic_stim_part1.pt")
        all_images[220:] = torch.load(f"{args.imagery_data_path}/nsddata_stimuli/stimuli/nsdsynthetic/nsd_synthetic_stim_part2_sub{args.subj}.pt")
        voxels, _ = utils.load_nsd_synthetic(subject=args.subj, average=False, nest=True, data_root=args.imagery_data_path)
    elif args.mode == "shared1000":
        _, _, x_test, test_nsd_ids = utils.load_nsd(subject=args.subj, data_path=args.data_path)
        voxels = torch.mean(x_test, dim=1, keepdim=True)
        with h5py.File(f"{args.data_path}/coco_images_224_float16.hdf5", "r") as f:
            images = f["images"]
            all_images = torch.zeros((len(test_nsd_ids), 3, 224, 224))
            for i, idx in enumerate(test_nsd_ids):
                all_images[i] = torch.from_numpy(images[idx])
    else:
        all_images = torch.load(f"{args.imagery_data_path}/nsddata_stimuli/stimuli/imagery_stimuli_18.pt")
        voxels, _ = utils.load_nsd_mental_imagery(
            subject=args.subj,
            mode=args.mode,
            stimtype="all",
            average=True,
            nest=False,
            data_root=args.imagery_data_path,
        )
        voxels = voxels[:12]
    return voxels, all_images


def two_way_identification(all_recons, all_images, model, preprocess, device, feature_layer=None, return_avg=False):
    preds = model(torch.stack([preprocess(recon) for recon in all_recons], dim=0).to(device))
    reals = model(torch.stack([preprocess(indiv) for indiv in all_images], dim=0).to(device))
    if feature_layer is None:
        preds = preds.detach().float().flatten(1).cpu().numpy()
        reals = reals.detach().float().flatten(1).cpu().numpy()
    else:
        preds = preds[feature_layer].detach().float().flatten(1).cpu().numpy()
        reals = reals[feature_layer].detach().float().flatten(1).cpu().numpy()

    r = np.corrcoef(reals.T, preds.T, rowvar=False)
    n = len(all_images)
    r = r[:n, n:]
    congruents = np.diag(r)

    success_counts = []
    total_comparisons = n - 1
    for i in range(n):
        correlations = r[:, i]
        congruent = congruents[i]
        successes = np.sum(correlations < congruent) - 1
        success_counts.append(successes / total_comparisons)
    return float(np.mean(success_counts)) if return_avg else success_counts


def get_pix_corr(all_images, all_recons, return_avg=False):
    preprocess = transforms.Compose([transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR)])
    all_images_flattened = preprocess(all_images).reshape(len(all_images), -1).cpu()
    all_recons_flattened = preprocess(all_recons).reshape(len(all_recons), -1).cpu()
    correlations = [np.corrcoef(all_images_flattened[i], all_recons_flattened[i])[0][1] for i in range(len(all_images))]
    return float(np.mean(correlations)) if return_avg else correlations


def get_ssim(all_images, all_recons, return_avg=False):
    preprocess = transforms.Compose([transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR)])
    img_gray = rgb2gray(preprocess(all_images).permute((0, 2, 3, 1)).cpu())
    recon_gray = rgb2gray(preprocess(all_recons).permute((0, 2, 3, 1)).cpu())
    scores = [
        structural_similarity(rec, img, channel_axis=None, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1.0)
        for img, rec in zip(img_gray, recon_gray)
    ]
    return float(np.mean(scores)) if return_avg else scores


def load_subject_masks(args):
    for base in [args.cache_dir, args.data_path]:
        mask_path = Path(base) / "brain_region_masks.hdf5"
        if not mask_path.exists():
            continue
        brain_region_masks = {}
        with h5py.File(mask_path, "r") as file:
            for subject in file.keys():
                subject_group = file[subject]
                brain_region_masks[subject] = {
                    "nsd_general": subject_group["nsd_general"][:],
                    "V1": subject_group["V1"][:],
                    "V2": subject_group["V2"][:],
                    "V3": subject_group["V3"][:],
                    "V4": subject_group["V4"][:],
                    "higher_vis": subject_group["higher_vis"][:],
                    "EVC": subject_group["V1"][:] | subject_group["V2"][:] | subject_group["V3"][:] | subject_group["V4"][:],
                }
        return brain_region_masks[f"subj0{args.subj}"]
    raise FileNotFoundError("brain_region_masks.hdf5 not found in cache_dir or data_path")


def get_brain_correlation(subject_masks, all_recons, voxels, device, args):
    gnet = None
    for base in [args.cache_dir, args.data_path]:
        model_path = Path(base) / "gnet_multisubject.pt"
        if model_path.exists():
            gnet = GNet8_Encoder(device=device, subject=args.subj, model_path=str(model_path))
            break
    if gnet is None:
        raise FileNotFoundError("gnet_multisubject.pt not found in cache_dir or data_path")

    recon_list = [transforms.ToPILImage()(all_recons[i].detach()) for i in range(all_recons.shape[0])]
    pec = PearsonCorrCoef(num_outputs=len(recon_list))
    beta_primes = gnet.predict(recon_list)

    region_brain_correlations = {}
    for region, mask in subject_masks.items():
        if voxels.ndim == 3:
            voxel_region = voxels[:, 0, mask]
        else:
            voxel_region = voxels[:, mask]
        score = pec(voxel_region.moveaxis(0, 1), beta_primes[:, mask].moveaxis(0, 1)).tolist()
        region_brain_correlations[region] = score
    return region_brain_correlations


def compute_image_metrics(args, final_recons, all_images, voxels, device):
    alex_model = create_feature_extractor(alexnet(weights=AlexNet_Weights.IMAGENET1K_V1), return_nodes=["features.4", "features.11"]).to(device)
    alex_model.eval().requires_grad_(False)
    preprocess_alexnet = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    inception_model = create_feature_extractor(inception_v3(weights=Inception_V3_Weights.DEFAULT), return_nodes=["avgpool"]).to(device)
    inception_model.eval().requires_grad_(False)
    preprocess_inception = transforms.Compose([
        transforms.Resize(342, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    import clip

    clip_model, _ = clip.load("ViT-L/14", device=device)
    preprocess_clip = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]),
    ])

    eff_model = create_feature_extractor(efficientnet_b1(weights=EfficientNet_B1_Weights.DEFAULT), return_nodes=["avgpool"]).to(device)
    eff_model.eval().requires_grad_(False)
    preprocess_efficientnet = transforms.Compose([
        transforms.Resize(255, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    swav_model = torch.hub.load("facebookresearch/swav:main", "resnet50")
    swav_model = create_feature_extractor(swav_model, return_nodes=["avgpool"]).to(device)
    swav_model.eval().requires_grad_(False)
    preprocess_swav = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    subject_masks = load_subject_masks(args)

    metrics_data = {
        "sample": [],
        "repetition": [],
        "PixCorr": [],
        "SSIM": [],
        "AlexNet(2)": [],
        "AlexNet(5)": [],
        "InceptionV3": [],
        "CLIP": [],
        "EffNet-B": [],
        "SwAV": [],
        "Brain Corr. nsd_general": [],
        "Brain Corr. higher_vis": [],
        "Brain Corr. EVC": [],
    }

    for repetition in tqdm(range(final_recons.shape[1]), desc="Computing image metrics", file=sys.stdout):
        with open(os.devnull, "w") as fnull, contextlib.redirect_stdout(fnull), contextlib.redirect_stderr(fnull):
            rep_recons = final_recons[:, repetition]
            pixcorr = get_pix_corr(all_images, rep_recons)
            ssim = get_ssim(all_images, rep_recons)
            alexnet2 = two_way_identification(rep_recons.to(device).float(), all_images, alex_model, preprocess_alexnet, device, "features.4")
            alexnet5 = two_way_identification(rep_recons.to(device).float(), all_images, alex_model, preprocess_alexnet, device, "features.11")
            inception = two_way_identification(rep_recons.float(), all_images.float(), inception_model, preprocess_inception, device, "avgpool")
            clip_scores = two_way_identification(rep_recons, all_images, clip_model.encode_image, preprocess_clip, device, None)

            gt_eff = eff_model(preprocess_efficientnet(all_images.to(device)))["avgpool"].reshape(len(all_images), -1).cpu().numpy()
            pred_eff = eff_model(preprocess_efficientnet(rep_recons.to(device)))["avgpool"].reshape(len(rep_recons), -1).cpu().numpy()
            effnet = [sp.spatial.distance.correlation(gt_eff[i], pred_eff[i]) for i in range(len(gt_eff))]

            gt_swav = swav_model(preprocess_swav(all_images.to(device)))["avgpool"].reshape(len(all_images), -1).cpu().numpy()
            pred_swav = swav_model(preprocess_swav(rep_recons.to(device)))["avgpool"].reshape(len(rep_recons), -1).cpu().numpy()
            swav = [sp.spatial.distance.correlation(gt_swav[i], pred_swav[i]) for i in range(len(gt_swav))]

            region_brain_correlations = get_brain_correlation(subject_masks, rep_recons, voxels, device, args)

        metrics_data["sample"].extend(list(range(final_recons.shape[0])))
        metrics_data["repetition"].extend([repetition for _ in range(final_recons.shape[0])])
        metrics_data["PixCorr"].extend(pixcorr)
        metrics_data["SSIM"].extend(ssim)
        metrics_data["AlexNet(2)"].extend(alexnet2)
        metrics_data["AlexNet(5)"].extend(alexnet5)
        metrics_data["InceptionV3"].extend(inception)
        metrics_data["CLIP"].extend(clip_scores)
        metrics_data["EffNet-B"].extend(effnet)
        metrics_data["SwAV"].extend(swav)
        metrics_data["Brain Corr. nsd_general"].extend(region_brain_correlations["nsd_general"])
        metrics_data["Brain Corr. higher_vis"].extend(region_brain_correlations["higher_vis"])
        metrics_data["Brain Corr. EVC"].extend(region_brain_correlations["EVC"])

    df = pd.DataFrame(metrics_data)
    metrics_path = args.tables_dir / f"{args.model_name}_all_recons_{args.mode}.csv"
    df.to_csv(metrics_path, sep="\t", index=False)
    mean_metrics = df.drop(columns=["sample", "repetition"]).mean()
    avg_metrics_path = args.tables_dir / f"{args.model_name}_all_recons_{args.mode}_avg.csv"
    avg_df = mean_metrics.rename_axis("Metric").reset_index(name="Value")
    avg_df.to_csv(avg_metrics_path, sep="\t", index=False)
    print(avg_df.to_string(index=False))
    print(f"Saved image metrics to {metrics_path}")
    print(f"Saved averaged image metrics to {avg_metrics_path}")


def generate_reference_captions(all_images, device, max_length):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained("microsoft/git-large-coco")
    git_text_model = GitForCausalLMClipEmb.from_pretrained("microsoft/git-large-coco")
    git_text_model.to(device)
    git_text_model.eval().requires_grad_(False)

    all_git_generated_captions = []
    with torch.no_grad():
        for img in tqdm(all_images, desc="Generating image captions"):
            pil_image = transforms.ToPILImage()(img.cpu())
            inputs = processor(images=pil_image, return_tensors="pt").pixel_values.to(device)
            outputs = git_text_model.git.image_encoder(inputs).last_hidden_state
            generated_ids = git_text_model.generate(pixel_values=outputs, max_length=max_length)
            decoded_caption = processor.batch_decode(generated_ids, skip_special_tokens=True)
            all_git_generated_captions.append(decoded_caption[0])
    return np.array(all_git_generated_captions, dtype=object)


def compute_caption_metrics(args, all_images, device):
    import evaluate
    from sentence_transformers import SentenceTransformer, util
    from transformers import AutoProcessor
    from transformers import AutoTokenizer
    from transformers import CLIPModel

    if args.mode not in {"vision", "imagery", "shared1000"}:
        raise ValueError("Caption evaluation is only supported for vision / imagery / shared1000 modes")

    if args.mode == "shared1000":
        shared_caption_path = args.eval_dir / "shared1000_imgcaptions.pt"
        if shared_caption_path.exists():
            all_git_generated_captions = torch.load(shared_caption_path, weights_only=False)
        else:
            all_git_generated_captions = generate_reference_captions(all_images, device, args.recon_caption_max_length)
            torch.save(all_git_generated_captions, shared_caption_path)
        all_captions = all_git_generated_captions
    else:
        all_git_generated_captions = generate_reference_captions(all_images[:12], device, args.recon_caption_max_length)
        all_captions = np.load(f"{args.imagery_data_path}/preprocessed_data/captions_18.npy", allow_pickle=True)[:12]

    pred_caption_path = args.eval_dir / f"{args.model_name}_all_predcaptions_{args.mode}.pt"
    all_predcaptions = torch.load(pred_caption_path, weights_only=False)
    all_predcaptions = np.array(all_predcaptions, dtype=object)[: len(all_captions)]
    all_git_generated_captions = np.array(all_git_generated_captions, dtype=object)[: len(all_captions)]

    meteor = evaluate.load("meteor")
    rouge = evaluate.load("rouge")
    meteor_img_ref = meteor.compute(predictions=all_git_generated_captions, references=all_captions)
    meteor_brain_ref = meteor.compute(predictions=all_predcaptions, references=all_captions)
    meteor_brain_img = meteor.compute(predictions=all_predcaptions, references=all_git_generated_captions)

    rouge_img_ref = rouge.compute(predictions=all_git_generated_captions, references=all_captions)
    rouge_brain_ref = rouge.compute(predictions=all_predcaptions, references=all_captions)
    rouge_brain_img = rouge.compute(predictions=all_predcaptions, references=all_git_generated_captions)

    sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    with torch.no_grad():
        embedding_brain = sentence_model.encode(all_predcaptions, convert_to_tensor=True)
        embedding_captions = sentence_model.encode(all_captions, convert_to_tensor=True)
        embedding_images = sentence_model.encode(all_git_generated_captions, convert_to_tensor=True)
        ss_sim_brain_img = util.pytorch_cos_sim(embedding_brain, embedding_images).cpu()
        ss_sim_brain_cap = util.pytorch_cos_sim(embedding_brain, embedding_captions).cpu()
        ss_sim_img_cap = util.pytorch_cos_sim(embedding_images, embedding_captions).cpu()

    tokenizer_b = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    clip_b = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        embedding_brain_b = clip_b.get_text_features(**tokenizer_b(list(all_predcaptions), return_tensors="pt", padding=True))
        embedding_captions_b = clip_b.get_text_features(**tokenizer_b(list(all_captions), return_tensors="pt", padding=True))
        embedding_images_b = clip_b.get_text_features(**tokenizer_b(list(all_git_generated_captions), return_tensors="pt", padding=True))
        clip_b_sim_brain_img = util.pytorch_cos_sim(embedding_brain_b, embedding_images_b).cpu()
        clip_b_sim_brain_cap = util.pytorch_cos_sim(embedding_brain_b, embedding_captions_b).cpu()
        clip_b_sim_img_cap = util.pytorch_cos_sim(embedding_images_b, embedding_captions_b).cpu()

    tokenizer_l = AutoTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    clip_l = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
    with torch.no_grad():
        embedding_brain_l = clip_l.get_text_features(**tokenizer_l(list(all_predcaptions), return_tensors="pt", padding=True))
        embedding_captions_l = clip_l.get_text_features(**tokenizer_l(list(all_captions), return_tensors="pt", padding=True))
        embedding_images_l = clip_l.get_text_features(**tokenizer_l(list(all_git_generated_captions), return_tensors="pt", padding=True))
        clip_l_sim_brain_img = util.pytorch_cos_sim(embedding_brain_l, embedding_images_l).cpu()
        clip_l_sim_brain_cap = util.pytorch_cos_sim(embedding_brain_l, embedding_captions_l).cpu()
        clip_l_sim_img_cap = util.pytorch_cos_sim(embedding_images_l, embedding_captions_l).cpu()

    caption_metrics = {
        "Rouge1_img_ref": rouge_img_ref["rouge1"],
        "Rouge1_brain_ref": rouge_brain_ref["rouge1"],
        "Rouge1_brain_img": rouge_brain_img["rouge1"],
        "Rouge1_relative": (rouge_brain_img["rouge1"] / rouge_img_ref["rouge1"]),
        "RougeL_img_ref": rouge_img_ref["rougeL"],
        "RougeL_brain_ref": rouge_brain_ref["rougeL"],
        "RougeL_brain_img": rouge_brain_img["rougeL"],
        "RougeL_relative": (rouge_brain_img["rougeL"] / rouge_img_ref["rougeL"]),
        "Meteor_img_ref": meteor_img_ref["meteor"],
        "Meteor_brain_ref": meteor_brain_ref["meteor"],
        "Meteor_brain_img": meteor_brain_img["meteor"],
        "Meteor_relative": (meteor_brain_img["meteor"] / meteor_img_ref["meteor"]),
        "Sentence_img_ref": ss_sim_img_cap.diag().mean().item(),
        "Sentence_brain_ref": ss_sim_brain_cap.diag().mean().item(),
        "Sentence_brain_img": ss_sim_brain_img.diag().mean().item(),
        "Sentence_relative": (ss_sim_brain_img.diag().mean() / ss_sim_img_cap.diag().mean()).item(),
        "CLIP-B_img_ref": clip_b_sim_img_cap.diag().mean().item(),
        "CLIP-B_brain_ref": clip_b_sim_brain_cap.diag().mean().item(),
        "CLIP-B_brain_img": clip_b_sim_brain_img.diag().mean().item(),
        "CLIP-B_relative": (clip_b_sim_brain_img.diag().mean() / clip_b_sim_img_cap.diag().mean()).item(),
        "CLIP-L_img_ref": clip_l_sim_img_cap.diag().mean().item(),
        "CLIP-L_brain_ref": clip_l_sim_brain_cap.diag().mean().item(),
        "CLIP-L_brain_img": clip_l_sim_brain_img.diag().mean().item(),
        "CLIP-L_relative": (clip_l_sim_brain_img.diag().mean() / clip_l_sim_img_cap.diag().mean()).item(),
    }

    out_path = args.tables_dir / f"{args.model_name}_all_recons_{args.mode}_caption_metrics.csv"
    caption_df = pd.Series(caption_metrics, name="Value").rename_axis("Metric").reset_index()
    caption_df.to_csv(out_path, sep="\t", index=False)
    print(caption_df.to_string(index=False))
    print(f"Saved caption metrics to {out_path}")


def run_evaluation(args, device):
    if maybe_skip_evaluation(args):
        return

    voxels, all_images = load_eval_data(args, device)
    all_recons_path = Path(args.all_recons_path) if args.all_recons_path else args.eval_dir / f"{args.model_name}_all_recons_{args.mode}.pt"
    final_recons = torch.load(all_recons_path)

    target_dim = 512
    gen_rep = final_recons.shape[1]
    num_test = final_recons.shape[0]
    if final_recons.shape[-1] != target_dim:
        resize_transform = transforms.Resize((target_dim, target_dim))
        resized = torch.zeros((num_test, gen_rep, 3, target_dim, target_dim))
        for sample in range(num_test):
            for rep in range(gen_rep):
                resized[sample, rep] = resize_transform(final_recons[sample, rep])
        final_recons = resized
    final_recons = final_recons.to(torch.float32)

    if args.mode in {"vision", "imagery"}:
        all_images = all_images[:12]
        final_recons = final_recons[:12]

    if args.criteria in {"all", "image"}:
        compute_image_metrics(args, final_recons, all_images, voxels, device)
    if args.criteria in {"all", "caption"}:
        compute_caption_metrics(args, all_images, device)


def main():
    args = resolve_paths(parse_args())
    device = get_device()
    utils.seed_everything(args.seed)

    run_stages = set(args.run)
    if "all" in run_stages:
        run_stages = {"train", "test", "eval"}

    if "train" in run_stages:
        run_training(args, device)
    if "test" in run_stages:
        run_inference(args, device)
    if "eval" in run_stages:
        run_evaluation(args, device)


if __name__ == "__main__":
    main()
