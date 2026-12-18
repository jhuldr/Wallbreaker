import torch
from torch import nn
import torch.nn.functional as F


class DualPathLevelAdapterBase(nn.Module):
    def __init__(self, c_hidden, r_embed_dim, phase_count=2):
        super().__init__()
        self.c_hidden = c_hidden
        self.phase_count = phase_count
        self.time_gates = nn.ModuleList(
            [nn.Sequential(nn.SiLU(), nn.Linear(r_embed_dim, len(c_hidden) * phase_count)) for _ in range(1)]
        )

    def get_gate(self, r_embed, level_idx, phase_idx):
        gates = torch.sigmoid(self.time_gates[0](r_embed))
        gate_index = level_idx * self.phase_count + phase_idx
        return gates[:, gate_index].view(-1, 1, 1, 1)


class StageCTopDownAdapter(DualPathLevelAdapterBase):
    def __init__(self, c_cond, c_hidden, r_embed_dim):
        super().__init__(c_hidden=c_hidden, r_embed_dim=r_embed_dim, phase_count=2)
        self.down_proj = nn.ModuleList([nn.Linear(c_cond, c) for c in c_hidden])
        self.up_proj = nn.ModuleList([nn.Linear(c_cond, c) for c in c_hidden])

    def inject(self, x, clip, r_embed, level_idx, phase="down"):
        clip_summary = clip.mean(dim=1)
        if phase == "down":
            residual = self.down_proj[level_idx](clip_summary)
            gate = self.get_gate(r_embed, level_idx, 0)
        else:
            residual = self.up_proj[level_idx](clip_summary)
            gate = self.get_gate(r_embed, level_idx, 1)
        residual = residual[:, :, None, None].to(x.dtype)
        return x + gate.to(x.dtype) * residual


class StageBBottomUpAdapter(DualPathLevelAdapterBase):
    def __init__(self, c_effnet, c_hidden, r_embed_dim):
        super().__init__(c_hidden=c_hidden, r_embed_dim=r_embed_dim, phase_count=2)
        self.down_proj = nn.ModuleList([nn.Conv2d(c_effnet, c, kernel_size=1) for c in c_hidden])
        self.up_proj = nn.ModuleList([nn.Conv2d(c_effnet, c, kernel_size=1) for c in c_hidden])

    def inject(self, x, effnet, r_embed, level_idx, phase="down"):
        if effnet.shape[0] != x.shape[0]:
            if effnet.shape[0] == 1:
                effnet = effnet.expand(x.shape[0], *effnet.shape[1:])
            else:
                repeat_factor = (x.shape[0] + effnet.shape[0] - 1) // effnet.shape[0]
                effnet = effnet.repeat(repeat_factor, *([1] * (effnet.ndim - 1)))[: x.shape[0]]
        effnet_resized = F.interpolate(effnet.float(), size=x.shape[-2:], mode="bilinear", align_corners=True)
        if phase == "down":
            residual = self.down_proj[level_idx](effnet_resized)
            gate = self.get_gate(r_embed, level_idx, 0)
        else:
            residual = self.up_proj[level_idx](effnet_resized)
            gate = self.get_gate(r_embed, level_idx, 1)
        if gate.shape[0] != residual.shape[0]:
            if gate.shape[0] == 1:
                gate = gate.expand(residual.shape[0], *gate.shape[1:])
            else:
                repeat_factor = (residual.shape[0] + gate.shape[0] - 1) // gate.shape[0]
                gate = gate.repeat(repeat_factor, *([1] * (gate.ndim - 1)))[: residual.shape[0]]
        return x + gate.to(x.dtype) * residual.to(x.dtype)
