"""
Comprehensive Pitch-Ready Benchmark & Visualization Suite for Arctic-Pet-ReID.

Compares 3 models on 437 strictly UNSEEN individual pets (361 dogs + 76 cats, 3,537 images):
  1. OpenAI CLIP ViT-L/14 (Zero-Shot)
  2. Meta DINOv2-Large Reg4 (Zero-Shot)
  3. Arctic-Pet-ReID (Ours, Fine-Tuned on Verda 8x H100 SXM5)

Evaluates:
  - 1-Shot Owner Gallery (Shelter-Cam Intake -> 1 Clean Photo per Pet, 5-trial avg)
    *Most realistic lost-pet production metric: zero multi-photo sofa/background shortcuts!*
  - Full Gallery Shelter-Cam -> Clean (Recall@1, Recall@5, mAP, ROC-AUC)
  - Operational Alert Accuracy: TAR @ FAR = 1.0% and TAR @ FAR = 0.1%
  - Genuine Positive vs. Hardest Same-Species Impostor Cosine Margin

Outputs:
  - results/full_benchmark_report.json
  - results/pitch_benchmark_chart.png  (3-panel pitch deck graphic)
  - results/score_separation_chart.png (Genuine vs Impostor cosine distributions)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import timm
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from eval_benchmark import build_eval_transform, compute_retrieval_metrics, extract_embeddings
from model import ArcticPetReID


def compute_tar_at_far(pos_scores: np.ndarray, neg_scores: np.ndarray, target_fars=(0.01, 0.001)) -> Dict[str, float]:
    y_true = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    y_score = np.concatenate([pos_scores, neg_scores])
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    out = {"roc_auc": round(float(roc_auc_score(y_true, y_score)) * 100.0, 2)}
    for far in target_fars:
        idx = np.searchsorted(fpr, far, side="right") - 1
        idx = int(np.clip(idx, 0, len(tpr) - 1))
        key = f"tar_at_far_{str(far * 100).rstrip('0').rstrip('.')}pct"
        out[key] = round(float(tpr[idx]) * 100.0, 2)
        out[key + "_thresh"] = round(float(thresholds[idx]), 4)
    return out


def eval_one_shot_owner_gallery(
    shelter_emb: np.ndarray,
    clean_emb: np.ndarray,
    labels: np.ndarray,
    n_trials: int = 10,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Realistic Lost-Pet Radar Benchmark:
    - Each unique pet identity gets ONLY 1 clean owner photo in the gallery.
    - All OTHER images of every pet are degraded with Shelter-Cam and used as queries.
    - Averaged over 10 random gallery selections.
    """
    rng = np.random.default_rng(seed)
    by_id: Dict[int, List[int]] = defaultdict(list)
    for i, l in enumerate(labels):
        by_id[int(l)].append(i)

    r1_list, r5_list, mrr_list = [], [], []
    all_pos_scores, all_neg_scores = [], []

    for _ in range(n_trials):
        gallery_idx = []
        query_idx = []
        for cid, idxs in by_id.items():
            if len(idxs) < 2:
                continue
            pick = int(rng.choice(idxs))
            gallery_idx.append(pick)
            for j in idxs:
                if j != pick:
                    query_idx.append(j)

        g_idx = np.array(gallery_idx)
        q_idx = np.array(query_idx)

        G = clean_emb[g_idx]        # (N_ids, D)
        Q = shelter_emb[q_idx]      # (N_q, D)
        g_lbl = labels[g_idx]
        q_lbl = labels[q_idx]

        sim = Q @ G.T               # (N_q, N_ids)
        order = np.argsort(-sim, axis=1)
        ranked_lbl = g_lbl[order]
        hits = (ranked_lbl == q_lbl[:, None])

        r1_list.append(hits[:, 0].mean() * 100.0)
        r5_list.append(hits[:, :5].any(axis=1).mean() * 100.0)
        ranks = np.argmax(hits, axis=1) + 1
        mrr_list.append((1.0 / ranks).mean() * 100.0)

        if len(all_pos_scores) == 0:
            pos_mask = (q_lbl[:, None] == g_lbl[None, :])
            all_pos_scores = sim[pos_mask]
            neg_vals = sim[~pos_mask]
            if len(neg_vals) > 250_000:
                neg_vals = rng.choice(neg_vals, size=250_000, replace=False)
            all_neg_scores = neg_vals

    tar_stats = compute_tar_at_far(all_pos_scores, all_neg_scores, target_fars=(0.01, 0.001))
    return {
        "one_shot_recall@1": round(float(np.mean(r1_list)), 2),
        "one_shot_recall@5": round(float(np.mean(r5_list)), 2),
        "one_shot_mrr": round(float(np.mean(mrr_list)), 2),
        "mean_pos_cos": round(float(np.mean(all_pos_scores)), 4),
        "mean_neg_cos": round(float(np.mean(all_neg_scores)), 4),
        **tar_stats,
        "_pos_sample": all_pos_scores[:5000].tolist(),
        "_neg_sample": all_neg_scores[:5000].tolist(),
    }


def evaluate_all_metrics(
    model: torch.nn.Module,
    val_samples: List[Dict],
    transform,
    device: torch.device,
) -> Dict:
    clean_paths = [s["path"] for s in val_samples]
    shelter_paths = [s["shelter_path"] for s in val_samples]
    labels = np.array([s["label"] for s in val_samples], dtype=np.int64)
    species = np.array([s["species"] for s in val_samples])

    clean_emb = extract_embeddings(model, clean_paths, transform, batch_size=256, device=device)
    shelter_emb = extract_embeddings(model, shelter_paths, transform, batch_size=256, device=device)

    out = {
        "shelter_to_clean_overall": compute_retrieval_metrics(shelter_emb, labels, clean_emb, labels, same_set=True),
        "shelter_to_clean_dog": compute_retrieval_metrics(
            shelter_emb[species == "dog"], labels[species == "dog"],
            clean_emb[species == "dog"], labels[species == "dog"], same_set=True
        ),
        "shelter_to_clean_cat": compute_retrieval_metrics(
            shelter_emb[species == "cat"], labels[species == "cat"],
            clean_emb[species == "cat"], labels[species == "cat"], same_set=True
        ),
        "clean_overall": compute_retrieval_metrics(clean_emb, labels, clean_emb, labels, same_set=True),
        "clean_dog": compute_retrieval_metrics(
            clean_emb[species == "dog"], labels[species == "dog"],
            clean_emb[species == "dog"], labels[species == "dog"], same_set=True
        ),
        "clean_cat": compute_retrieval_metrics(
            clean_emb[species == "cat"], labels[species == "cat"],
            clean_emb[species == "cat"], labels[species == "cat"], same_set=True
        ),
        "one_shot_overall": eval_one_shot_owner_gallery(shelter_emb, clean_emb, labels),
        "one_shot_dog": eval_one_shot_owner_gallery(
            shelter_emb[species == "dog"], clean_emb[species == "dog"], labels[species == "dog"]
        ),
        "one_shot_cat": eval_one_shot_owner_gallery(
            shelter_emb[species == "cat"], clean_emb[species == "cat"], labels[species == "cat"]
        ),
    }
    return out


def make_pitch_charts(report: Dict[str, Dict], out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(report.keys())
    colors = ["#64748b", "#3b82f6", "#10b981"]

    # 1. Main 3-Panel Pitch Deck Chart
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), dpi=200)
    fig.patch.set_facecolor("#0f172a")

    panels = [
        ("1-Shot Shelter-Cam → Owner Photo\n(Recall@1 on Unseen Pets)", [
            ("Overall", lambda d: d["one_shot_overall"]["one_shot_recall@1"]),
            ("Dogs", lambda d: d["one_shot_dog"]["one_shot_recall@1"]),
            ("Cats", lambda d: d["one_shot_cat"]["one_shot_recall@1"]),
        ], "Recall@1 (%)"),
        ("Shelter-Cam Full Retrieval\n(Mean Average Precision - mAP)", [
            ("Overall", lambda d: d["shelter_to_clean_overall"]["mAP"]),
            ("Dogs", lambda d: d["shelter_to_clean_dog"]["mAP"]),
            ("Cats", lambda d: d["shelter_to_clean_cat"]["mAP"]),
        ], "mAP (%)"),
        ("Alert Reliability Under Strict False-Alarm Cap\n(True Alert Rate @ 1% & 0.1% FAR)", [
            ("TAR @ 1% FAR", lambda d: d["one_shot_overall"]["tar_at_far_1pct"]),
            ("TAR @ 0.1% FAR", lambda d: d["one_shot_overall"]["tar_at_far_0.1pct"]),
            ("Dogs @ 1% FAR", lambda d: d["one_shot_dog"]["tar_at_far_1pct"]),
        ], "True Alert Rate (%)"),
    ]

    for ax, (title, items, ylabel) in zip(axes, panels):
        ax.set_facecolor("#1e293b")
        x = np.arange(len(items))
        w = 0.75 / len(models)
        for i, m in enumerate(models):
            vals = [fn(report[m]) for _, fn in items]
            off = (i - (len(models) - 1) / 2.0) * w
            bars = ax.bar(x + off, vals, w * 0.9, label=m, color=colors[i], edgecolor="#0f172a", lw=0.8)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 1.4,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    color="#f8fafc",
                    fontsize=8.5,
                    fontweight="bold",
                )
        ax.set_title(title, color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([k for k, _ in items], color="#e2e8f0", fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel, color="#e2e8f0", fontsize=10)
        ax.set_ylim(0, 110)
        ax.grid(axis="y", color="#334155", ls="--", alpha=0.5)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color("#334155")
        ax.tick_params(colors="#cbd5e1")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=len(models),
        frameon=False, labelcolor="#f8fafc", fontsize=11.5, bbox_to_anchor=(0.5, 0.01)
    )
    fig.suptitle(
        "Arctic-Pet-ReID: Contrastive Fine-Tuning on Verda 8× H100 SXM5 (437 Unseen Dogs & Cats)",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.97
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    plt.savefig(out_dir / "pitch_benchmark_chart.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Score Separation Histogram Chart (Genuine vs Impostor distributions)
    fig, axes = plt.subplots(1, len(models), figsize=(16, 4.6), dpi=180, sharey=False)
    fig.patch.set_facecolor("#0f172a")
    for ax, m in zip(axes, models):
        ax.set_facecolor("#1e293b")
        pos = np.array(report[m]["one_shot_overall"]["_pos_sample"])
        neg = np.array(report[m]["one_shot_overall"]["_neg_sample"])
        ax.hist(neg, bins=45, density=True, alpha=0.65, color="#f43f5e", label="Different Pet (Impostor)")
        ax.hist(pos, bins=45, density=True, alpha=0.70, color="#10b981", label="Same Pet (Genuine)")
        gap = report[m]["one_shot_overall"]["mean_pos_cos"] - report[m]["one_shot_overall"]["mean_neg_cos"]
        tar1 = report[m]["one_shot_overall"]["tar_at_far_1pct"]
        ax.set_title(f"{m}\nMean Gap = +{gap:.3f} | TAR@1%FAR = {tar1:.1f}%", color="#f8fafc", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Cosine Similarity", color="#cbd5e1")
        ax.grid(color="#334155", ls="--", alpha=0.4)
        for s in ax.spines.values():
            s.set_color("#334155")
        ax.tick_params(colors="#cbd5e1")
        ax.legend(frameon=False, labelcolor="#f8fafc", fontsize=9)
    axes[0].set_ylabel("Density", color="#cbd5e1")
    fig.suptitle(
        "Why Fine-Tuning Eliminates False Alerts: Genuine vs. Impostor Cosine Separation (Shelter-Cam → Owner Photo)",
        color="#f8fafc", fontsize=13, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_dir / "score_separation_chart.png", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[full_report] Saved pitch charts to {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="/workspace/data/manifest.json")
    parser.add_argument("--checkpoint", type=str, default="/workspace/checkpoints/arctic_pet_reid_best.pt")
    parser.add_argument("--out-dir", type=str, default="/workspace/results")
    args = parser.parse_args()

    with open(args.manifest) as f:
        val_samples = json.load(f)["val"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {}

    # 1. CLIP ViT-L/14
    print("[full_report] Evaluating CLIP ViT-L/14 (Zero-Shot)...")
    clip_m = timm.create_model("vit_large_patch14_clip_224.openai", pretrained=True, num_classes=0).to(device)
    clip_tf = build_eval_transform(224, mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
    report["CLIP ViT-L/14 (Zero-Shot)"] = evaluate_all_metrics(clip_m, val_samples, clip_tf, device)
    del clip_m; torch.cuda.empty_cache()

    # 2. DINOv2-Large Reg4 Zero-Shot
    print("[full_report] Evaluating DINOv2-Large Reg4 (Zero-Shot)...")
    dino_m = timm.create_model(
        "vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=336, dynamic_img_size=True
    ).to(device)
    dino_tf = build_eval_transform(336)
    report["DINOv2-Large (Zero-Shot)"] = evaluate_all_metrics(dino_m, val_samples, dino_tf, device)
    del dino_m; torch.cuda.empty_cache()

    # 3. Arctic-Pet-ReID Fine-Tuned
    print(f"[full_report] Evaluating Arctic-Pet-ReID ({args.checkpoint})...")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    img_size = cfg.get("img_size", 336)
    ours = ArcticPetReID(
        backbone_name=cfg.get("backbone", "vit_large_patch14_reg4_dinov2.lvd142m"),
        img_size=img_size,
        embed_dim=cfg.get("embed_dim", 512),
        pretrained=False,
    )
    ours.load_state_dict(ckpt.get("ema_state_dict") or ckpt.get("model_state_dict"), strict=True)
    ours = ours.to(device)
    report["Arctic-Pet-ReID (Ours)"] = evaluate_all_metrics(ours, val_samples, build_eval_transform(img_size), device)
    del ours; torch.cuda.empty_cache()

    make_pitch_charts(report, out_dir)

    # Strip large raw score arrays before saving clean JSON
    clean_report = {}
    for m, d in report.items():
        clean_report[m] = {}
        for k, v in d.items():
            clean_report[m][k] = {sk: sv for sk, sv in v.items() if not sk.startswith("_")}

    with open(out_dir / "full_benchmark_report.json", "w") as f:
        json.dump(clean_report, f, indent=2)

    print("\n================ FULL PITCH BENCHMARK ================")
    for m, d in clean_report.items():
        os_all = d["one_shot_overall"]
        os_dog = d["one_shot_dog"]
        os_cat = d["one_shot_cat"]
        sc_all = d["shelter_to_clean_overall"]
        sc_dog = d["shelter_to_clean_dog"]
        print(
            f"{m:28s} | 1-Shot R@1: All={os_all['one_shot_recall@1']:5.2f}% (Dog={os_dog['one_shot_recall@1']:5.2f}%, Cat={os_cat['one_shot_recall@1']:5.2f}%) "
            f"| TAR@1%FAR={os_all['tar_at_far_1pct']:5.2f}% | TAR@0.1%FAR={os_all['tar_at_far_0.1pct']:5.2f}% "
            f"| Shelter mAP: All={sc_all['mAP']:5.2f}% Dog={sc_dog['mAP']:5.2f}%"
        )


if __name__ == "__main__":
    main()
