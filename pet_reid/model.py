"""
Arctic-Pet-ReID Model Architecture & Multi-GPU Contrastive Metric Learning Losses.

Architecture:
- Backbone: DINOv2-Large with Registers (vit_large_patch14_reg4_dinov2.lvd142m)
- Pooling: Hybrid [CLS || GeM-pooled Spatial Patches] -> 2048-d
- Neck: LayerNorm -> Linear(2048 -> 512) -> BNNeck -> L2-Normalized Biometric Embedding

Losses (designed for 8x H100 NVLink DDP):
- SubCenterArcFace (K=3 sub-centers per pet identity): handles pose/angle variation
- Differentiable Cross-GPU AllGather Multi-Similarity Loss: mines hard positives
  and hard negatives across ALL 512 embeddings (128 simultaneous pets) across 8 GPUs!
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import timm
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class GeM1d(nn.Module):
    """Generalized Mean Pooling over spatial patch tokens."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N_patches, D) -> compute GeM in fp32 for numerical stability
        p = self.p.float().clamp(min=1.0, max=6.0)
        x_pos = F.gelu(x.float()).clamp(min=1e-4)
        pooled = x_pos.pow(p).mean(dim=1).pow(1.0 / p)
        return pooled.to(x.dtype)


class ArcticPetReID(nn.Module):
    """
    Individual Pet Biometric Re-Identification Encoder.
    Outputs L2-normalized 512-d embeddings optimized for cosine-similarity retrieval.
    """

    def __init__(
        self,
        backbone_name: str = "vit_large_patch14_reg4_dinov2.lvd142m",
        img_size: int = 336,
        embed_dim: int = 512,
        pretrained: bool = True,
        drop_path_rate: float = 0.15,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.img_size = img_size
        self.embed_dim = embed_dim

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            img_size=img_size,
            dynamic_img_size=True,
            drop_path_rate=drop_path_rate,
        )
        feat_dim = self.backbone.num_features  # 1024 for ViT-L
        self.num_prefix_tokens = getattr(self.backbone, "num_prefix_tokens", 1)

        self.gem = GeM1d(p=3.0)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Dropout(p=0.15),
            nn.Linear(feat_dim * 2, embed_dim, bias=False),
            nn.BatchNorm1d(embed_dim),
        )
        # Initialize BNNeck weight & disable bias shift for cleaner angular geometry
        nn.init.constant_(self.head[-1].weight, 1.0)
        nn.init.constant_(self.head[-1].bias, 0.0)
        self.head[-1].bias.requires_grad_(False)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone.forward_features(x)  # (B, prefix + H*W, D)
        cls_tok = tokens[:, 0]
        patch_toks = tokens[:, self.num_prefix_tokens :]
        gem_tok = self.gem(patch_toks)
        combined = torch.cat([cls_tok, gem_tok], dim=-1)
        return combined

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        emb = self.head(feat)
        return F.normalize(emb.float(), p=2, dim=-1)


class SubCenterArcFace(nn.Module):
    """
    Sub-Center ArcFace Loss (Deng et al., ECCV 2020).
    Uses K sub-centers per identity so front-facing, side-profile, and kennel-occluded
    photos of the same pet form multi-modal angular clusters without collapsing.
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        k: int = 3,
        s: float = 30.0,
        m: float = 0.45,
        label_smoothing: float = 0.05,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.k = k
        self.s = s
        self.m = m
        self.label_smoothing = label_smoothing

        self.weight = nn.Parameter(torch.empty(num_classes * k, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Compute in fp32 for angular precision
        emb = F.normalize(embeddings.float(), p=2, dim=-1)
        w = F.normalize(self.weight.float(), p=2, dim=-1)

        cos_all = F.linear(emb, w)  # (B, C * K)
        cos_all = cos_all.view(-1, self.num_classes, self.k)
        cosine, _ = cos_all.max(dim=-1)  # (B, C) - best sub-center per identity
        cosine = cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)

        sine = torch.sqrt((1.0 - cosine * cosine).clamp(min=1e-6))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        logits = logits * self.s
        return F.cross_entropy(logits, labels.long(), label_smoothing=self.label_smoothing)


class _AllGatherWithGrad(torch.autograd.Function):
    """Differentiable all_gather across DDP ranks (preserves local rank gradients)."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
            return tensor
        world_size = dist.get_world_size()
        ctx.rank = dist.get_rank()
        ctx.batch_size = tensor.shape[0]
        gathered = [torch.empty_like(tensor) for _ in range(world_size)]
        dist.all_gather(gathered, tensor.contiguous())
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
            return grad_output
        grad_output = grad_output.contiguous()
        dist.all_reduce(grad_output, op=dist.ReduceOp.SUM)
        start = ctx.rank * ctx.batch_size
        end = start + ctx.batch_size
        return grad_output[start:end]


def all_gather_embeddings(emb: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return emb, labels
    all_emb = _AllGatherWithGrad.apply(emb)
    world_size = dist.get_world_size()
    gathered_labels = [torch.empty_like(labels) for _ in range(world_size)]
    dist.all_gather(gathered_labels, labels.contiguous())
    all_labels = torch.cat(gathered_labels, dim=0)
    return all_emb, all_labels


class MultiSimilarityLoss(nn.Module):
    """
    Multi-Similarity Loss (Wang et al., CVPR 2019).
    Directly optimizes cosine-similarity separation between hardest positive pairs
    and hardest same-breed/lookalike negative pairs across the global 8-GPU batch.
    """

    def __init__(self, alpha: float = 2.0, beta: float = 40.0, base: float = 0.5, eps: float = 0.1):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.base = base
        self.eps = eps

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = F.normalize(embeddings.float(), p=2, dim=-1)
        sim = torch.matmul(emb, emb.t())  # (N, N)
        n = emb.size(0)
        device = emb.device

        labels = labels.view(-1, 1)
        pos_mask = labels.eq(labels.t()) & ~torch.eye(n, dtype=torch.bool, device=device)
        neg_mask = ~labels.eq(labels.t())

        losses = []
        for i in range(n):
            pos_s = sim[i][pos_mask[i]]
            neg_s = sim[i][neg_mask[i]]
            if pos_s.numel() == 0 or neg_s.numel() == 0:
                continue

            # Hard pair mining
            hard_neg = neg_s[neg_s + self.eps > pos_s.min()]
            hard_pos = pos_s[pos_s - self.eps < neg_s.max()]
            if hard_pos.numel() == 0:
                hard_pos = pos_s
            if hard_neg.numel() == 0:
                hard_neg = neg_s

            pos_loss = (1.0 / self.alpha) * torch.log1p(torch.sum(torch.exp(-self.alpha * (hard_pos - self.base))))
            neg_loss = (1.0 / self.beta) * torch.log1p(torch.sum(torch.exp(self.beta * (hard_neg - self.base))))
            losses.append(pos_loss + neg_loss)

        if not losses:
            return emb.sum() * 0.0
        return torch.stack(losses).mean()


def get_param_groups_llrd(
    model: ArcticPetReID,
    base_lr: float = 1.5e-4,
    head_lr: float = 1.5e-3,
    weight_decay: float = 0.05,
    layer_decay: float = 0.85,
):
    """Layer-wise Learning Rate Decay for ViT-Large (24 blocks) + fast head LR."""
    num_layers = len(model.backbone.blocks) + 2  # patch_embed=0, blocks=1..24, norm/head=25

    def get_layer_id(name: str) -> int:
        if name.startswith("backbone.patch_embed") or name.startswith("backbone.cls_token") or name.startswith("backbone.pos_embed") or name.startswith("backbone.reg_token"):
            return 0
        if name.startswith("backbone.blocks."):
            return int(name.split(".")[2]) + 1
        return num_layers - 1

    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_decay = param.ndim <= 1 or name.endswith(".bias") or "pos_embed" in name or "cls_token" in name or "reg_token" in name
        wd = 0.0 if no_decay else weight_decay

        if not name.startswith("backbone."):
            lr = head_lr
            key = ("head", wd)
        else:
            lid = get_layer_id(name)
            scale = layer_decay ** (num_layers - 1 - lid)
            lr = base_lr * scale
            key = (f"layer_{lid}", wd)

        if key not in groups:
            groups[key] = {"params": [], "lr": lr, "weight_decay": wd}
        groups[key]["params"].append(param)

    return list(groups.values())
