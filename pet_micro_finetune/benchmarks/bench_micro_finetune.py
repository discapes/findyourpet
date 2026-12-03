"""
Rigorous 100-Pet Unseen Shelter-Intake Benchmark on Verda NVIDIA B200.

Evaluates 4 approaches on 100 strictly held-out unseen pets (each with 3 owner photos
and 1 unseen Shelter-Cam degraded intake photo hidden among ~6,500 shelter distractors):
  1. Zero-Shot DINOv2-Large
  2. Zero-Shot SigLIP-SO400M
  3. Zero-Shot Dual Fused (DINOv2-L + SigLIP-SO400M)
  4. Ours: Live Per-Pet Micro-Fine-Tune on Verda B200 (~1s custom adapter per lost pet)

Outputs JSON + console summary table with Recall@1/5/10, MRR, ROC-AUC, FPR@95%TPR,
Score Margin, Fine-Tune Speed (ms & models/min), and Gallery Scan Throughput (photos/sec).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backbone import DualPetBackbone
from micro_finetuner import MicroFineTuneEngine

ROOT = Path(os.environ.get("PET_MICRO_ROOT", "/workspace/pet_micro"))


def compute_rank_metrics(pos_scores: List[float], neg_scores_list: List[np.ndarray]) -> Dict[str, float]:
    r1 = r5 = r10 = 0
    mrr = 0.0
    all_y = []
    all_s = []
    margins = []
    hard_neg_top1 = []

    for ps, ns in zip(pos_scores, neg_scores_list):
        # Rank = 1 + number of gallery distractors strictly beating the true held-out shelter photo
        rank = 1 + int(np.sum(ns >= ps))
        if rank <= 1:
            r1 += 1
        if rank <= 5:
            r5 += 1
        if rank <= 10:
            r10 += 1
        mrr += 1.0 / rank

        hardest_neg = float(np.max(ns))
        margins.append(ps - hardest_neg)
        hard_neg_top1.append(hardest_neg)

        # For ROC-AUC, evaluate against Top-50 hardest distractors per pet (brutally hard test!)
        top50 = np.partition(ns, -50)[-50:] if len(ns) > 50 else ns
        all_y.append(1)
        all_s.append(ps)
        all_y.extend([0] * len(top50))
        all_s.extend(top50.tolist())

    n = len(pos_scores)
    auc = float(roc_auc_score(all_y, all_s))

    # FPR @ 95% TPR against top-50 hard lookalikes
    thresh_95 = float(np.percentile(pos_scores, 5))
    neg_flat = [s for y, s in zip(all_y, all_s) if y == 0]
    fpr95 = float(np.mean([s >= thresh_95 for s in neg_flat]))

    return {
        "recall_at_1": round(100.0 * r1 / n, 2),
        "recall_at_5": round(100.0 * r5 / n, 2),
        "recall_at_10": round(100.0 * r10 / n, 2),
        "mrr": round(mrr / n, 4),
        "hard50_roc_auc": round(auc, 4),
        "hard50_fpr_at_95tpr": round(100.0 * fpr95, 2),
        "mean_pos_score": round(float(np.mean(pos_scores)), 4),
        "mean_hardest_neg": round(float(np.mean(hard_neg_top1)), 4),
        "mean_margin": round(float(np.mean(margins)), 4),
    }


def main():
    n_eval = int(os.environ.get("BENCH_N_PETS", "100"))
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    test_pets = manifest["test_pets"][:n_eval]

    backbone = DualPetBackbone(device="cuda", dtype=torch.bfloat16)
    engine = MicroFineTuneEngine(
        backbone=backbone,
        gallery_index_path=ROOT / "gallery_index.pt",
        adapters_dir=ROOT / "adapters_bench",
        device="cuda",
    )

    # Pre-encode all held-out Shelter-Cam degraded photos (unseen during per-pet training!)
    print(f"[bench] Encoding {len(test_pets)} unseen Shelter-Cam held-out photos...", flush=True)
    shelter_imgs = [Image.open(p["held_out_shelter"]).convert("RGB") for p in test_pets]
    sh_fused, sh_dino, sh_sig = backbone.encode_images(shelter_imgs, batch_size=64, return_parts=True)
    sh_fused = sh_fused.float()
    sh_dino = sh_dino.float()
    sh_sig = sh_sig.float()

    # Split gallery dogs 50/50 into:
    #   - Mining Bank (first half: historical dogs available when training the per-pet adapter)
    #   - Strictly Unseen Future Shelter Stream (second half: NEW dogs arriving AFTER training, ZERO overlap!)
    dog_indices = torch.nonzero(engine.species_masks["dog"], as_tuple=False).squeeze(-1)
    n_half = dog_indices.numel() // 2
    mining_idx = dog_indices[:n_half]
    unseen_future_idx = dog_indices[n_half:]

    # Restrict engine's mining bank ONLY to mining_idx so unseen_future_idx is 100% untouched during training!
    orig_mask = engine.species_masks["dog"].clone()
    mining_only_mask = torch.zeros_like(orig_mask)
    mining_only_mask[mining_idx] = True
    engine.species_masks["dog"] = mining_only_mask

    gal_fused_dogs = engine.gallery_fused[unseen_future_idx]
    gal_dino_dogs = engine.gallery_dino[unseen_future_idx]
    gal_sig_dogs = engine.gallery_siglip[unseen_future_idx]
    n_gal_dogs = int(gal_fused_dogs.shape[0])
    print(
        f"[bench] STRICT ZERO-LEAKAGE EVAL: mining_bank={int(mining_idx.numel())} dogs | "
        f"evaluating {len(test_pets)} unseen lost dogs vs {n_gal_dogs} STRICTLY UNSEEN future shelter dogs!",
        flush=True,
    )

    scores_dino_pos, scores_dino_neg = [], []
    scores_sig_pos, scores_sig_neg = [], []
    scores_fused_pos, scores_fused_neg = [], []
    scores_micro_pos, scores_micro_neg = [], []
    scores_micro_cos_pos, scores_micro_cos_neg = [], []

    total_times_ms = []
    train_times_ms = []
    scan_times_ms = []
    adapter_sizes = []

    t_all = time.perf_counter()
    for i, pet in enumerate(test_pets):
        owner_imgs = [Image.open(p).convert("RGB") for p in pet["owner_photos"]]

        # Zero-shot baselines from the 3 clean owner photos
        own_fused, own_dino, own_sig = backbone.encode_images(owner_imgs, batch_size=8, return_parts=True)
        c_dino = F.normalize(own_dino.float().mean(dim=0), dim=-1)
        c_sig = F.normalize(own_sig.float().mean(dim=0), dim=-1)
        c_fused = F.normalize(own_fused.float().mean(dim=0), dim=-1)

        scores_dino_pos.append(float((sh_dino[i] @ c_dino).item()))
        scores_dino_neg.append((gal_dino_dogs @ c_dino).cpu().numpy())

        scores_sig_pos.append(float((sh_sig[i] @ c_sig).item()))
        scores_sig_neg.append((gal_sig_dogs @ c_sig).cpu().numpy())

        scores_fused_pos.append(float((sh_fused[i] @ c_fused).item()))
        scores_fused_neg.append((gal_fused_dogs @ c_fused).cpu().numpy())

        # Live Per-Pet Micro-Fine-Tune on B200!
        adapter, m, _ = engine.finetune_pet(
            pet_id=pet["pet_id"],
            owner_images=owner_imgs,
            species="dog",
            n_views=36,
            steps=90,
            n_hard_neg=160,
            save_to_disk=(i < 10),  # save first 10 for instant demo inspection
            seed=100 + i,
        )
        total_times_ms.append(m.total_ms)
        train_times_ms.append(m.train_ms)
        adapter_sizes.append(m.adapter_bytes)

        # Scan full shelter gallery + unseen held-out shelter photo
        t_s = time.perf_counter()
        pos_prob, pos_cos = adapter.predict_proba(sh_fused[i : i + 1])
        neg_prob, neg_cos = adapter.predict_proba(gal_fused_dogs)
        torch.cuda.synchronize()
        scan_times_ms.append((time.perf_counter() - t_s) * 1000.0)

        scores_micro_pos.append(float(pos_prob[0].item()))
        scores_micro_neg.append(neg_prob.cpu().numpy())
        scores_micro_cos_pos.append(float(pos_cos[0].item()))
        scores_micro_cos_neg.append(neg_cos.cpu().numpy())

        if (i + 1) % 20 == 0 or i == 0:
            print(
                f"  [{i+1:3d}/{len(test_pets)}] pet={pet['pet_id']} | "
                f"finetune={m.total_ms:.0f}ms (train={m.train_ms:.0f}ms) | "
                f"scan={scan_times_ms[-1]:.2f}ms | "
                f"ZS_pos={scores_fused_pos[-1]:.3f} vs Micro_prob={scores_micro_pos[-1]:.3f}",
                flush=True,
            )

    wall_sec = time.perf_counter() - t_all
    results = {
        "hardware": torch.cuda.get_device_name(0),
        "n_unseen_test_pets": len(test_pets),
        "n_shelter_distractors": n_gal_dogs,
        "total_benchmark_wall_sec": round(wall_sec, 2),
        "speed": {
            "mean_finetune_total_ms": round(float(np.mean(total_times_ms)), 1),
            "p50_finetune_total_ms": round(float(np.percentile(total_times_ms, 50)), 1),
            "p95_finetune_total_ms": round(float(np.percentile(total_times_ms, 95)), 1),
            "mean_grad_steps_only_ms": round(float(np.mean(train_times_ms)), 1),
            "custom_models_per_minute_1xB200": round(60000.0 / float(np.mean(total_times_ms)), 1),
            "mean_gallery_scan_ms": round(float(np.mean(scan_times_ms)), 2),
            "scan_throughput_photos_per_sec": round(n_gal_dogs / (float(np.mean(scan_times_ms)) / 1000.0), 0),
            "mean_adapter_size_kb": round(float(np.mean(adapter_sizes)) / 1024.0, 1),
        },
        "methods": {
            "zeroshot_dinov2_large": compute_rank_metrics(scores_dino_pos, scores_dino_neg),
            "zeroshot_siglip_so400m": compute_rank_metrics(scores_sig_pos, scores_sig_neg),
            "zeroshot_dual_fused": compute_rank_metrics(scores_fused_pos, scores_fused_neg),
            "ours_per_pet_micro_finetune_prob": compute_rank_metrics(scores_micro_pos, scores_micro_neg),
            "ours_per_pet_micro_finetune_cos": compute_rank_metrics(scores_micro_cos_pos, scores_micro_cos_neg),
        },
    }

    out_path = ROOT / "micro_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2))
    print("\n================ BENCHMARK SUMMARY ================")
    print(json.dumps(results, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
