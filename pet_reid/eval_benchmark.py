"""
Rigorous Identity-Disjoint Pet Re-Identification Benchmark Suite.

Evaluates models on UNSEEN individual dogs & cats (zero overlap with training IDs):
1. Clean -> Clean Retrieval: Standard leave-one-out retrieval across all unseen pets.
2. Shelter-Cam -> Clean Retrieval: Realistic lost-pet scenario where a degraded shelter
   intake photo (kennel bars, fluorescent cast, low-res JPEG blur) queries a gallery
   of clean owner-uploaded photos!

Metrics:
- Recall@1, Recall@5, Recall@10
- mAP (Mean Average Precision)
- Verification ROC-AUC & Mean Genuine vs. Hard-Impostor Cosine Similarity Gap
Broken down by Overall, Dogs Only, and Cats Only.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from model import ArcticPetReID


class EvalImageDataset(Dataset):
    def __init__(self, paths: List[str], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), idx


def compute_retrieval_metrics(
    query_emb: np.ndarray,
    query_labels: np.ndarray,
    gallery_emb: np.ndarray,
    gallery_labels: np.ndarray,
    same_set: bool = False,
) -> Dict[str, float]:
    """
    Exact GPU-accelerated retrieval & verification metrics.
    query_emb: (Nq, D) L2-normalized
    gallery_emb: (Ng, D) L2-normalized
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q = torch.from_numpy(query_emb).to(device, dtype=torch.float32)
    g = torch.from_numpy(gallery_emb).to(device, dtype=torch.float32)
    q = F.normalize(q, p=2, dim=-1)
    g = F.normalize(g, p=2, dim=-1)

    sim = torch.matmul(q, g.t())  # (Nq, Ng)
    if same_set:
        # Exclude exact self-match
        sim.fill_diagonal_(-1e9)

    q_lbl = torch.from_numpy(query_labels).to(device)
    g_lbl = torch.from_numpy(gallery_labels).to(device)

    # Sort descending similarity
    sorted_sim, sorted_idx = torch.sort(sim, dim=1, descending=True)
    matched_labels = g_lbl[sorted_idx]  # (Nq, Ng)
    is_pos = matched_labels.eq(q_lbl.unsqueeze(1))  # (Nq, Ng)

    # Only keep queries that have at least 1 positive in gallery
    valid_q = is_pos.any(dim=1)
    is_pos = is_pos[valid_q]
    sorted_sim = sorted_sim[valid_q]

    r1 = is_pos[:, :1].any(dim=1).float().mean().item()
    r5 = is_pos[:, :5].any(dim=1).float().mean().item()
    r10 = is_pos[:, :10].any(dim=1).float().mean().item()

    # Mean Average Precision (mAP)
    cum_pos = is_pos.cumsum(dim=1).float()
    ranks = torch.arange(1, is_pos.size(1) + 1, device=device, dtype=torch.float32).unsqueeze(0)
    prec_at_k = cum_pos / ranks
    num_pos = is_pos.sum(dim=1).clamp(min=1).float()
    ap = (prec_at_k * is_pos.float()).sum(dim=1) / num_pos
    m_ap = ap.mean().item()

    # Verification stats: genuine positives vs hardest impostors
    # Sample pairs deterministically for ROC-AUC
    sim_cpu = sim[valid_q].cpu().numpy()
    q_l = query_labels[valid_q.cpu().numpy()]
    pos_mask = (q_l[:, None] == gallery_labels[None, :])
    if same_set:
        idx_valid = np.where(valid_q.cpu().numpy())[0]
        pos_mask[np.arange(len(idx_valid)), idx_valid] = False
    neg_mask = (q_l[:, None] != gallery_labels[None, :])

    pos_scores = sim_cpu[pos_mask]
    # Sample up to 200k negative pairs for fast exact-like AUC
    rng = np.random.default_rng(42)
    neg_all = sim_cpu[neg_mask]
    if len(neg_all) > 200_000:
        neg_scores = rng.choice(neg_all, size=200_000, replace=False)
    else:
        neg_scores = neg_all

    y_true = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    y_score = np.concatenate([pos_scores, neg_scores])
    auc = float(roc_auc_score(y_true, y_score))

    # Mean positive similarity vs mean top-1 hardest impostor similarity
    sim_neg_only = sim[valid_q].clone()
    sim_neg_only[torch.from_numpy(pos_mask).to(device)] = -1e9
    if same_set:
        sim_neg_only[torch.arange(len(idx_valid), device=device), torch.from_numpy(idx_valid).to(device)] = -1e9
    hardest_neg_mean = sim_neg_only.max(dim=1).values.mean().item()
    mean_pos = float(pos_scores.mean())

    return {
        "recall@1": round(r1 * 100.0, 2),
        "recall@5": round(r5 * 100.0, 2),
        "recall@10": round(r10 * 100.0, 2),
        "mAP": round(m_ap * 100.0, 2),
        "roc_auc": round(auc * 100.0, 2),
        "mean_pos_cos": round(mean_pos, 4),
        "mean_hardest_neg_cos": round(hardest_neg_mean, 4),
        "margin_gap": round(mean_pos - hardest_neg_mean, 4),
        "num_queries": int(valid_q.sum().item()),
    }


@torch.no_grad()
def extract_embeddings(
    model: nn.Module,
    paths: List[str],
    transform,
    batch_size: int = 256,
    num_workers: int = 16,
    device: torch.device = torch.device("cuda"),
) -> np.ndarray:
    ds = EvalImageDataset(paths, transform)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    model.eval()
    embs = []
    for imgs, _ in dl:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            feat = model(imgs)
        feat = F.normalize(feat.float(), p=2, dim=-1)
        embs.append(feat.cpu().numpy())
    return np.concatenate(embs, axis=0)


def evaluate_model_on_val(
    model: nn.Module,
    val_samples: List[Dict],
    transform,
    device: torch.device = torch.device("cuda"),
    batch_size: int = 256,
) -> Dict[str, Dict[str, float]]:
    clean_paths = [s["path"] for s in val_samples]
    shelter_paths = [s["shelter_path"] for s in val_samples]
    labels = np.array([s["label"] for s in val_samples], dtype=np.int64)
    species = np.array([s["species"] for s in val_samples])

    clean_emb = extract_embeddings(model, clean_paths, transform, batch_size=batch_size, device=device)
    shelter_emb = extract_embeddings(model, shelter_paths, transform, batch_size=batch_size, device=device)

    results = {}
    # 1. Clean -> Clean (overall, dog, cat)
    results["clean_overall"] = compute_retrieval_metrics(clean_emb, labels, clean_emb, labels, same_set=True)
    for sp in ["dog", "cat"]:
        m = species == sp
        results[f"clean_{sp}"] = compute_retrieval_metrics(clean_emb[m], labels[m], clean_emb[m], labels[m], same_set=True)

    # 2. Shelter-Cam Intake -> Clean Owner Gallery (excluding exact same source image!)
    # Note: same_set=True masks diagonal i==i so the shelter photo MUST match a DIFFERENT clean photo of the same pet!
    results["shelter_to_clean_overall"] = compute_retrieval_metrics(shelter_emb, labels, clean_emb, labels, same_set=True)
    for sp in ["dog", "cat"]:
        m = species == sp
        results[f"shelter_to_clean_{sp}"] = compute_retrieval_metrics(shelter_emb[m], labels[m], clean_emb[m], labels[m], same_set=True)

    return results


def build_eval_transform(img_size: int, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    return transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def generate_benchmark_chart(all_results: Dict[str, Dict], out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(all_results.keys())
    colors = ["#64748b", "#3b82f6", "#10b981", "#f59e0b"][: len(models)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=180)
    fig.patch.set_facecolor("#0f172a")

    scenarios = [
        ("Shelter-Cam Intake → Owner Gallery (Hardest Real-World)", [
            ("shelter_to_clean_overall", "Overall"),
            ("shelter_to_clean_dog", "Dogs"),
            ("shelter_to_clean_cat", "Cats"),
        ]),
        ("Clean → Clean Unseen Individual Re-ID", [
            ("clean_overall", "Overall"),
            ("clean_dog", "Dogs"),
            ("clean_cat", "Cats"),
        ]),
    ]

    for ax, (title, splits) in zip(axes, scenarios):
        ax.set_facecolor("#1e293b")
        x = np.arange(len(splits))
        width = 0.72 / len(models)

        for i, m_name in enumerate(models):
            vals = [all_results[m_name][k]["recall@1"] for k, _ in splits]
            offset = (i - (len(models) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width * 0.92, label=m_name, color=colors[i], edgecolor="#0f172a", linewidth=0.8)
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 1.5,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    color="#f8fafc",
                    fontsize=9.5,
                    fontweight="bold",
                )

        ax.set_title(title, color="#f8fafc", fontsize=12, fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in splits], color="#e2e8f0", fontsize=11, fontweight="bold")
        ax.set_ylabel("Recall@1 (%) on Unseen Pets", color="#e2e8f0", fontsize=11)
        ax.set_ylim(0, 108)
        ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.tick_params(colors="#cbd5e1")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(models),
        frameon=False,
        labelcolor="#f8fafc",
        fontsize=11,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Arctic-Pet-ReID: Individual Pet Identification Benchmark (Trained on Verda 8× H100 SXM5)",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[benchmark] Saved chart to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="/workspace/data/manifest.json")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="/workspace/results")
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--img-size", type=int, default=336)
    args = parser.parse_args()

    with open(args.manifest) as f:
        manifest = json.load(f)
    val_samples = manifest["val"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results_file = out_dir / "benchmark_results.json"
    all_results = {}
    if results_file.exists():
        with open(results_file) as f:
            all_results = json.load(f)

    if args.baselines_only or "CLIP ViT-L/14 (Zero-Shot)" not in all_results:
        print("\n[eval] Running Baseline 1: OpenAI CLIP ViT-L/14 (Zero-Shot)...")
        t0 = time.time()
        clip_model = timm.create_model("vit_large_patch14_clip_224.openai", pretrained=True, num_classes=0).to(device)
        clip_tf = build_eval_transform(224, mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
        all_results["CLIP ViT-L/14 (Zero-Shot)"] = evaluate_model_on_val(clip_model, val_samples, clip_tf, device=device)
        del clip_model
        torch.cuda.empty_cache()
        print(f"  Done in {time.time() - t0:.1f}s | Shelter->Clean R@1: {all_results['CLIP ViT-L/14 (Zero-Shot)']['shelter_to_clean_overall']['recall@1']}%")

    if args.baselines_only or "DINOv2-Large (Zero-Shot)" not in all_results:
        print("\n[eval] Running Baseline 2: Meta DINOv2-Large Reg4 (Zero-Shot)...")
        t0 = time.time()
        dino_model = timm.create_model(
            "vit_large_patch14_reg4_dinov2.lvd142m",
            pretrained=True,
            num_classes=0,
            img_size=args.img_size,
            dynamic_img_size=True,
        ).to(device)
        dino_tf = build_eval_transform(args.img_size)
        all_results["DINOv2-Large (Zero-Shot)"] = evaluate_model_on_val(dino_model, val_samples, dino_tf, device=device)
        del dino_model
        torch.cuda.empty_cache()
        print(f"  Done in {time.time() - t0:.1f}s | Shelter->Clean R@1: {all_results['DINOv2-Large (Zero-Shot)']['shelter_to_clean_overall']['recall@1']}%")

    if args.checkpoint and not args.baselines_only:
        print(f"\n[eval] Evaluating Fine-Tuned Arctic-Pet-ReID from {args.checkpoint}...")
        t0 = time.time()
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        img_size = cfg.get("img_size", args.img_size)
        model = ArcticPetReID(
            backbone_name=cfg.get("backbone", "vit_large_patch14_reg4_dinov2.lvd142m"),
            img_size=img_size,
            embed_dim=cfg.get("embed_dim", 512),
            pretrained=False,
        )
        state = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict")
        model.load_state_dict(state, strict=True)
        model = model.to(device)
        tf = build_eval_transform(img_size)
        all_results["Arctic-Pet-ReID (Ours, Fine-Tuned)"] = evaluate_model_on_val(model, val_samples, tf, device=device)
        del model
        torch.cuda.empty_cache()
        print(f"  Done in {time.time() - t0:.1f}s | Shelter->Clean R@1: {all_results['Arctic-Pet-ReID (Ours, Fine-Tuned)']['shelter_to_clean_overall']['recall@1']}%")

    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n================ BENCHMARK SUMMARY ================")
    for m_name, res in all_results.items():
        sc = res["shelter_to_clean_overall"]
        cl = res["clean_overall"]
        print(
            f"{m_name:36s} | Shelter→Clean R@1={sc['recall@1']:5.2f}% R@5={sc['recall@5']:5.2f}% mAP={sc['mAP']:5.2f}% AUC={sc['roc_auc']:5.2f}% "
            f"| Clean R@1={cl['recall@1']:5.2f}% mAP={cl['mAP']:5.2f}%"
        )

    if len(all_results) >= 2:
        generate_benchmark_chart(all_results, out_dir / "benchmark_chart.png")


if __name__ == "__main__":
    main()
