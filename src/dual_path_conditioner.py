import torch
import torch.nn as nn


class DualPathConditioner(nn.Module):
    def __init__(
        self,
        text_seq_dim=77,
        text_emb_dim=1280,
        image_seq_dim=1,
        image_emb_dim=768,
        blurry_dim=91168,
        blurry_pool_bins=256,
        hidden_dim=1024,
        dropout=0.1,
    ):
        super().__init__()
        self.text_seq_dim = text_seq_dim
        self.text_emb_dim = text_emb_dim
        self.image_seq_dim = image_seq_dim
        self.image_emb_dim = image_emb_dim
        self.blurry_dim = blurry_dim
        self.blurry_pool_bins = blurry_pool_bins

        td_input_dim = text_emb_dim + image_seq_dim * image_emb_dim
        bu_input_dim = blurry_pool_bins + image_seq_dim * image_emb_dim

        self.topdown_backbone = nn.Sequential(
            nn.LayerNorm(td_input_dim),
            nn.Linear(td_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.text_scale_head = nn.Linear(hidden_dim, text_emb_dim)
        self.text_bias_head = nn.Linear(hidden_dim, text_emb_dim)
        self.image_scale_head = nn.Linear(hidden_dim, image_seq_dim * image_emb_dim)
        self.image_bias_head = nn.Linear(hidden_dim, image_seq_dim * image_emb_dim)

        self.bottomup_backbone = nn.Sequential(
            nn.LayerNorm(bu_input_dim),
            nn.Linear(bu_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.blurry_scale_head = nn.Linear(hidden_dim, blurry_pool_bins)
        self.blurry_bias_head = nn.Linear(hidden_dim, blurry_pool_bins)

    def forward(self, text_cond, image_cond, blurry_cond):
        batch_size = text_cond.shape[0]

        text_pooled = text_cond.mean(dim=1)
        image_flat = image_cond.reshape(batch_size, -1)
        blurry_flat = blurry_cond.reshape(batch_size, -1)
        blurry_pooled = torch.nn.functional.adaptive_avg_pool1d(
            blurry_flat.unsqueeze(1),
            self.blurry_pool_bins,
        ).squeeze(1)

        td_features = self.topdown_backbone(torch.cat([text_pooled, image_flat], dim=1))
        text_scale = 1.0 + 0.1 * torch.tanh(self.text_scale_head(td_features)).unsqueeze(1)
        text_bias = 0.05 * self.text_bias_head(td_features).unsqueeze(1)
        image_scale = 1.0 + 0.1 * torch.tanh(self.image_scale_head(td_features)).reshape(batch_size, self.image_seq_dim, self.image_emb_dim)
        image_bias = 0.05 * self.image_bias_head(td_features).reshape(batch_size, self.image_seq_dim, self.image_emb_dim)

        adapted_text = text_cond * text_scale + text_bias
        adapted_image = image_cond * image_scale + image_bias

        bu_features = self.bottomup_backbone(torch.cat([blurry_pooled, image_flat], dim=1))
        blurry_scale_bins = 1.0 + 0.1 * torch.tanh(self.blurry_scale_head(bu_features))
        blurry_bias_bins = 0.02 * self.blurry_bias_head(bu_features)

        expanded_scale = torch.nn.functional.interpolate(
            blurry_scale_bins.unsqueeze(1),
            size=self.blurry_dim,
            mode="linear",
            align_corners=False,
        ).squeeze(1)
        expanded_bias = torch.nn.functional.interpolate(
            blurry_bias_bins.unsqueeze(1),
            size=self.blurry_dim,
            mode="linear",
            align_corners=False,
        ).squeeze(1)
        adapted_blurry = blurry_flat * expanded_scale + expanded_bias

        return {
            "text": adapted_text,
            "image": adapted_image,
            "blurry": adapted_blurry,
        }


def build_dual_path_conditioner(hidden_dim=1024, dropout=0.1, blurry_dim=91168, blurry_pool_bins=256):
    return DualPathConditioner(
        hidden_dim=hidden_dim,
        dropout=dropout,
        blurry_dim=blurry_dim,
        blurry_pool_bins=blurry_pool_bins,
    )
