"""
8x H100 SXM5 DistributedDataParallel Contrastive Training for Arctic-Pet-ReID.

Key design choices for peak accuracy & efficiency on Verda 8x H100:
- Global P x K Identity-Balanced Sampling across all 8 GPUs:
  16 distinct pets x 4 views = 64/GPU -> 512 global batch covering 128 unique pets/step!
- Differentiable Cross-GPU AllGather Multi-Similarity Loss over all 512 embeddings
  (leverages NVLink across 8x H100 to mine hardest same-breed impostors globally)
  combined with Sub-Center ArcFace (K=3 sub-centers per pet).
- Realistic Shelter-Cam Domain Augmentation (kennel bars, harsh fluorescent cast,
  intake webcam JPEG/blur) + asymmetric-preserving geometry (no horizontal flip!).
- BF16 mixed precision + Layer-wise LR decay + Cosine schedule + EMA weights.
- Evaluates on strictly identity-disjoint unseen dogs & cats (both Clean & Shelter-Cam)
  every eval interval and saves the best EMA checkpoint + training curves.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms

from augmentations import ShelterCamAugment
from eval_benchmark import build_eval_transform, evaluate_model_on_val
from model import (
    ArcticPetReID,
    MultiSimilarityLoss,
    SubCenterArcFace,
    all_gather_embeddings,
    get_param_groups_llrd,
)


class PetTrainDataset(Dataset):
    """Loads training pet images with realistic shelter-cam + biometric-safe augmentations."""

    def __init__(self, samples: List[Dict], img_size: int = 336):
        self.samples = samples
        self.shelter_aug = ShelterCamAugment(p_bars=0.35, p_light=0.55, p_degrade=0.45)

        # Notice: NO RandomHorizontalFlip! Coat spots, cheek blazes, and ear notches are asymmetric biometrics.
        self.geo_color_tf = transforms.Compose([
            transforms.RandomResizedCrop(
                img_size,
                scale=(0.62, 1.0),
                ratio=(0.82, 1.22),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomApply([
                transforms.RandomAffine(degrees=18, translate=(0.06, 0.06), shear=6)
            ], p=0.65),
            transforms.RandomApply([
                transforms.ColorJitter(brightness=0.28, contrast=0.28, saturation=0.25, hue=0.04)
            ], p=0.60),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.14), ratio=(0.3, 3.3), value="random"),
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        rec = self.samples[idx]
        img = Image.open(rec["path"]).convert("RGB")
        # Apply Shelter-Cam domain augmentation stochastically
        img = self.shelter_aug(img)
        tensor = self.geo_color_tf(img)
        return tensor, rec["label"]


class DistributedPKIdentitySampler(Sampler[int]):
    """
    Ensures every global step across all `world_size` GPUs contains:
    (world_size * P_per_gpu) DISTINCT pet identities x K views each.
    Guarantees every identity in the global batch has >= K-1 hard positives and
    hundreds of distinct negative identities across the 8x H100 AllGather pool!
    """

    def __init__(
        self,
        samples: List[Dict],
        p_per_gpu: int,
        k_views: int,
        steps_per_epoch: int,
        rank: int,
        world_size: int,
        seed: int = 42,
    ):
        self.p_per_gpu = p_per_gpu
        self.k_views = k_views
        self.steps_per_epoch = steps_per_epoch
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0

        self.id_to_indices: Dict[int, List[int]] = defaultdict(list)
        self.species_to_ids: Dict[str, List[int]] = defaultdict(list)
        seen_ids = set()
        for idx, rec in enumerate(samples):
            lbl = rec["label"]
            self.id_to_indices[lbl].append(idx)
            if lbl not in seen_ids:
                seen_ids.add(lbl)
                self.species_to_ids[rec["species"]].append(lbl)

        self.all_ids = sorted(self.id_to_indices.keys())
        self.dog_ids = sorted(self.species_to_ids.get("dog", []))
        self.cat_ids = sorted(self.species_to_ids.get("cat", []))
        self.global_p = p_per_gpu * world_size

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 9973)
        indices: List[int] = []

        # Build a shuffled stream with slight cat upsampling (35% cats / 65% dogs)
        # so both species get rich contrastive batches every single step!
        n_cats_per_step = max(8, int(self.global_p * 0.35)) if self.cat_ids else 0
        n_dogs_per_step = self.global_p - n_cats_per_step

        dog_pool = list(self.dog_ids)
        cat_pool = list(self.cat_ids)
        rng.shuffle(dog_pool)
        rng.shuffle(cat_pool)
        di, ci = 0, 0

        for _ in range(self.steps_per_epoch):
            step_ids = []
            # Draw dogs without replacement until pool exhausted
            while len(step_ids) < n_dogs_per_step and dog_pool:
                if di >= len(dog_pool):
                    rng.shuffle(dog_pool)
                    di = 0
                step_ids.append(dog_pool[di])
                di += 1

            # Draw cats without replacement until pool exhausted
            cats_drawn = 0
            while cats_drawn < n_cats_per_step and cat_pool:
                if ci >= len(cat_pool):
                    rng.shuffle(cat_pool)
                    ci = 0
                step_ids.append(cat_pool[ci])
                ci += 1
                cats_drawn += 1

            rng.shuffle(step_ids)
            # Slice this rank's P distinct identities
            my_ids = step_ids[self.rank * self.p_per_gpu : (self.rank + 1) * self.p_per_gpu]
            for cid in my_ids:
                pool = self.id_to_indices[cid]
                if len(pool) >= self.k_views:
                    chosen = rng.sample(pool, self.k_views)
                else:
                    chosen = list(pool) + rng.choices(pool, k=self.k_views - len(pool))
                indices.extend(chosen)

        return iter(indices)

    def __len__(self) -> int:
        return self.steps_per_epoch * self.p_per_gpu * self.k_views


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        # Ramp decay from 0.9 to target decay during early steps
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def plot_training_curve(history: List[Dict], out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not history:
        return
    steps = [h["step"] for h in history]
    sc_r1 = [h["shelter_to_clean_r1"] for h in history]
    cl_r1 = [h["clean_r1"] for h in history]
    sc_map = [h["shelter_to_clean_map"] for h in history]
    losses = [h["train_loss"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.grid(color="#334155", linestyle="--", alpha=0.5)
        for s in ax.spines.values():
            s.set_color("#334155")
        ax.tick_params(colors="#cbd5e1")

    ax1.plot(steps, sc_r1, "o-", color="#10b981", lw=2.5, label="Shelter→Clean Recall@1")
    ax1.plot(steps, cl_r1, "s-", color="#38bdf8", lw=2.2, label="Clean→Clean Recall@1")
    ax1.plot(steps, sc_map, "^--", color="#f59e0b", lw=2.0, label="Shelter→Clean mAP")
    ax1.set_title("Unseen Pet Re-ID Accuracy Over Training", color="#f8fafc", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Global Optimizer Step (Batch = 512 on 8× H100)", color="#cbd5e1")
    ax1.set_ylabel("Score (%)", color="#cbd5e1")
    ax1.legend(frameon=False, labelcolor="#f8fafc")

    ax2.plot(steps, losses, "o-", color="#f43f5e", lw=2.3, label="ArcFace + AllGather MS Loss")
    ax2.set_title("Contrastive + Sub-Center ArcFace Loss", color="#f8fafc", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Global Optimizer Step", color="#cbd5e1")
    ax2.set_ylabel("Loss", color="#cbd5e1")
    ax2.legend(frameon=False, labelcolor="#f8fafc")

    fig.suptitle("Arctic-Pet-ReID Training Dynamics (Verda 8× H100 SXM5)", color="#f8fafc", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="/workspace/data/manifest.json")
    parser.add_argument("--out-dir", type=str, default="/workspace/checkpoints")
    parser.add_argument("--results-dir", type=str, default="/workspace/results")
    parser.add_argument("--backbone", type=str, default="vit_large_patch14_reg4_dinov2.lvd142m")
    parser.add_argument("--img-size", type=int, default=336)
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--p-per-gpu", type=int, default=16)
    parser.add_argument("--k-views", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--base-lr", type=float, default=1.2e-4)
    parser.add_argument("--head-lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--ms-weight", type=float, default=0.75)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Init DDP
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    seed = args.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    with open(args.manifest) as f:
        manifest = json.load(f)
    train_samples = manifest["train"]
    val_samples = manifest["val"]
    num_classes = manifest["stats"]["total_train_identities"]

    if rank == 0:
        print(f"=== Arctic-Pet-ReID DDP Training on {world_size}x H100 ===")
        print(f"Train: {len(train_samples)} imgs / {num_classes} IDs | Val (unseen): {len(val_samples)} imgs / {manifest['stats']['total_val_identities']} IDs")
        print(f"Global batch: {world_size * args.p_per_gpu * args.k_views} ({world_size * args.p_per_gpu} IDs x {args.k_views} views)")

    # Download pretrained weights on rank 0 first to avoid race condition
    if rank == 0:
        _tmp = ArcticPetReID(backbone_name=args.backbone, img_size=args.img_size, embed_dim=args.embed_dim, pretrained=True)
        del _tmp
    dist.barrier()

    model = ArcticPetReID(
        backbone_name=args.backbone,
        img_size=args.img_size,
        embed_dim=args.embed_dim,
        pretrained=True,
        drop_path_rate=0.15,
    ).to(device)
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    arcface = SubCenterArcFace(
        in_features=args.embed_dim,
        num_classes=num_classes,
        k=3,
        s=30.0,
        m=0.45,
        label_smoothing=0.05,
    ).to(device)
    ms_loss_fn = MultiSimilarityLoss(alpha=2.0, beta=40.0, base=0.5, eps=0.1)

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    ddp_arcface = DDP(arcface, device_ids=[local_rank], find_unused_parameters=False)
    ema = ModelEMA(ddp_model.module, decay=0.992) if rank == 0 else None

    param_groups = get_param_groups_llrd(
        ddp_model.module,
        base_lr=args.base_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        layer_decay=0.85,
    )
    param_groups.append({"params": list(ddp_arcface.parameters()), "lr": args.head_lr, "weight_decay": 1e-4})

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = max(50, int(total_steps * 0.08))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_ds = PetTrainDataset(train_samples, img_size=args.img_size)
    sampler = DistributedPKIdentitySampler(
        train_samples,
        p_per_gpu=args.p_per_gpu,
        k_views=args.k_views,
        steps_per_epoch=args.steps_per_epoch,
        rank=rank,
        world_size=world_size,
        seed=args.seed,
    )
    batch_size_per_gpu = args.p_per_gpu * args.k_views
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size_per_gpu,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    eval_tf = build_eval_transform(args.img_size)

    out_dir = Path(args.out_dir)
    results_dir = Path(args.results_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    history: List[Dict] = []
    global_step = 0
    t_train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        ddp_model.train()
        ddp_arcface.train()

        ep_loss_sum = 0.0
        ep_arc_sum = 0.0
        ep_ms_sum = 0.0
        ep_steps = 0
        t_ep = time.time()

        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                emb = ddp_model(imgs)
                loss_arc = ddp_arcface(emb, labels)
                # Gather all 512 embeddings across 8x H100 via NVLink!
                all_emb, all_labels = all_gather_embeddings(emb, labels)
                loss_ms = ms_loss_fn(all_emb, all_labels)
                loss = loss_arc + args.ms_weight * loss_ms

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(ddp_model.parameters()) + list(ddp_arcface.parameters()),
                max_norm=2.0,
            )
            optimizer.step()
            scheduler.step()
            global_step += 1

            if rank == 0 and ema is not None:
                ema.update(ddp_model.module, global_step)

            ep_loss_sum += loss.item()
            ep_arc_sum += loss_arc.item()
            ep_ms_sum += loss_ms.item()
            ep_steps += 1

        # Average epoch loss across ranks
        stats_t = torch.tensor([ep_loss_sum, ep_arc_sum, ep_ms_sum, ep_steps], device=device)
        dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
        avg_loss = (stats_t[0] / stats_t[3]).item()
        avg_arc = (stats_t[1] / stats_t[3]).item()
        avg_ms = (stats_t[2] / stats_t[3]).item()
        ep_sec = time.time() - t_ep
        imgs_per_sec = (ep_steps * batch_size_per_gpu * world_size) / max(ep_sec, 1e-3)

        # Evaluate on strictly unseen validation pets on rank 0
        if rank == 0:
            t_ev = time.time()
            val_res = evaluate_model_on_val(ema.ema, val_samples, eval_tf, device=device, batch_size=256)
            sc = val_res["shelter_to_clean_overall"]
            cl = val_res["clean_overall"]
            sc_dog = val_res["shelter_to_clean_dog"]["recall@1"]
            sc_cat = val_res["shelter_to_clean_cat"]["recall@1"]
            ev_sec = time.time() - t_ev

            composite = 0.65 * sc["recall@1"] + 0.35 * cl["recall@1"]
            print(
                f"[Ep {epoch:02d}/{args.epochs} | Step {global_step:4d} | {ep_sec:4.1f}s ({imgs_per_sec:5.0f} img/s)] "
                f"loss={avg_loss:.3f} (arc={avg_arc:.3f}, ms={avg_ms:.3f}) | "
                f"Shelter→Clean R@1={sc['recall@1']:5.2f}% (Dog={sc_dog:5.2f}%, Cat={sc_cat:5.2f}%) mAP={sc['mAP']:5.2f}% AUC={sc['roc_auc']:5.2f}% | "
                f"Clean R@1={cl['recall@1']:5.2f}% (eval {ev_sec:.1f}s)",
                flush=True,
            )

            history.append({
                "epoch": epoch,
                "step": global_step,
                "train_loss": round(avg_loss, 4),
                "arc_loss": round(avg_arc, 4),
                "ms_loss": round(avg_ms, 4),
                "imgs_per_sec": round(imgs_per_sec, 1),
                "shelter_to_clean_r1": sc["recall@1"],
                "shelter_to_clean_r5": sc["recall@5"],
                "shelter_to_clean_map": sc["mAP"],
                "shelter_to_clean_auc": sc["roc_auc"],
                "shelter_to_clean_dog_r1": sc_dog,
                "shelter_to_clean_cat_r1": sc_cat,
                "clean_r1": cl["recall@1"],
                "clean_map": cl["mAP"],
                "elapsed_sec": round(time.time() - t_train_start, 1),
            })

            if composite > best_score:
                best_score = composite
                ckpt = {
                    "config": {
                        "backbone": args.backbone,
                        "img_size": args.img_size,
                        "embed_dim": args.embed_dim,
                        "world_size": world_size,
                        "global_batch_size": world_size * args.p_per_gpu * args.k_views,
                    },
                    "epoch": epoch,
                    "step": global_step,
                    "best_composite": best_score,
                    "val_metrics": val_res,
                    "ema_state_dict": ema.ema.state_dict(),
                    "model_state_dict": ddp_model.module.state_dict(),
                }
                torch.save(ckpt, out_dir / "arctic_pet_reid_best.pt")
                print(f"  >>> Saved NEW BEST checkpoint (composite={best_score:.2f})!", flush=True)

            with open(results_dir / "training_history.json", "w") as f:
                json.dump(history, f, indent=2)
            plot_training_curve(history, results_dir / "training_curve.png")

        dist.barrier()

    if rank == 0:
        total_min = (time.time() - t_train_start) / 60.0
        print(f"\n=== TRAINING COMPLETE in {total_min:.2f} minutes! Best composite={best_score:.2f} ===")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
