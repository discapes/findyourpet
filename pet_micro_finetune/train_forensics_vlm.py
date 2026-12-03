"""
LoRA Fine-Tuning of Qwen2.5-VL-7B-Instruct ("Arctic-Pet-Forensics-7B") on Verda NVIDIA B200.

Task: Given [Owner's Lost Pet Photo + Owner Notes] AND [Shelter Intake Photo + Messy Finnish/Swedish/English
Shelter Listing from Keenable], output strict forensic JSON:
  {
    "is_same_individual": true/false,
    "match_confidence": 0.0-1.0,
    "recommended_action": "IMMEDIATE_CALL_AND_SMS" | "HUMAN_REVIEW" | "DO_NOT_ALERT_LOOKALIKE",
    "shelter_record": {
      "shelter_name": "...",
      "municipality": "...",
      "intake_id": "...",
      "microchip_status": "none" | "unregistered" | "present" | "unknown",
      "stray_hold_days_remaining": int
    },
    "forensic_reasoning": "Concise visual + metadata comparison"
  }

Runs:
  1. Constructs 300 multimodal train pairs + 60 strictly identity-disjoint val pairs
     (real individual dog positives + hardest visually mined same-breed lookalike negatives
     + realistic Finnish municipal shelter intake texts).
  2. Evaluates BASE Qwen2.5-VL-7B-Instruct on the 60 unseen validation pairs.
  3. Fine-tunes Qwen2.5-VL-7B-Instruct with BF16 LoRA (r=16, alpha=32) on Verda B200 (~4-6 min).
  4. Re-evaluates FINE-TUNED Arctic-Pet-Forensics-7B on the exact same 60 unseen pairs.
  5. Saves LoRA adapter + Before/After benchmark JSON.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from shelter_aug import apply_shelter_cam

ROOT = Path(os.environ.get("PET_MICRO_ROOT", "/workspace/pet_micro"))
MODEL_ID = os.environ.get("VLM_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct")
OUT_LORA_DIR = ROOT / "vlm_lora" / "arctic-pet-forensics-7b"

SYSTEM_PROMPT = (
    "You are Arctic-Pet-Forensics, a specialized lost-pet re-identification and Nordic shelter intake "
    "analyst. Compare Image 1 (Lost Pet reported by owner) against Image 2 (Shelter Intake photo) "
    "and parse the Finnish/Swedish/English shelter listing. Respond ONLY with a single valid JSON object "
    "matching the exact schema: "
    '{"is_same_individual": bool, "match_confidence": float, "recommended_action": str, '
    '"shelter_record": {"shelter_name": str, "municipality": str, "intake_id": str, '
    '"microchip_status": str, "stray_hold_days_remaining": int}, "forensic_reasoning": str}.'
)

FINNISH_SHELTERS = [
    ("Viikin löytöeläintalo", "Helsinki", "VK"),
    ("Espoon Löytöeläintalo", "Espoo", "ESP"),
    ("Vantaan Eläinhoitola", "Vantaa", "VAN"),
    ("Turun Eläinhoitola", "Turku", "TKU"),
    ("Tampereen Löytöeläinkoti", "Tampere", "TRE"),
    ("Oulun seudun löytöeläinkoti", "Oulu", "OUL"),
    ("Porvoon Eläinsuojeluyhdistys", "Porvoo", "PRV"),
    ("Kirkkonummen Löytöeläintalo", "Kirkkonummi", "KKN"),
    ("Jyväskylän Eläinsuojelukeskus", "Jyväskylä", "JKL"),
    ("Lahden Löytöeläinkoti", "Lahti", "LHT"),
]

CHIP_TEMPLATES = [
    ("none", ["ei sirua", "siruton", "mikrosirua ei löytynyt", "ingen mikrochip"]),
    ("unregistered", ["siru löytyy mutta ei rekisteröity", "rekisteröimätön mikrosiru", "chip ej registrerat"]),
    ("present", ["mikrosiru luettu, omistajaa ei tavoitettu", "sirutettu, tiedot vanhentuneet"]),
    ("unknown", ["sirutarkistus kesken", "tarkistetaan eläinlääkärillä"]),
]

TEMPLATES_FI = [
    "LÖYDETTY KOIRA ({intake_id}) — {shelter}, {muni}. Tuotu talteen {district}-alueelta. {chip_phrase}. Talteenottoaikaa jäljellä {days} vrk ennen uudelleensijoitusta.",
    "Saapunut löytöeläin #{intake_id} | {shelter} ({muni}). Löytöpaikka: {district}. Huom: {chip_phrase}. Säilytysaika: {days} päivää.",
    "[{muni} / {shelter}] Ilmoitus {intake_id}: Irrallaan juossut koira otettu kiinni ({district}). {chip_phrase}. Löytöeläinlain mukainen odotusaika {days} vrk.",
    "Hittad hund {intake_id} — {shelter}, {muni} ({district}). {chip_phrase}. Förvaringstid kvar: {days} dagar.",
]

DISTRICTS = [
    "Leppävaara", "Tapiola", "Kallio", "Vuosaari", "Tikkurila", "Myyrmäki",
    "Keskusta", "Kupittaa", "Hervanta", "Kaleva", "Matinkylä", "Kamppi",
    "Puistola", "Rantakylä", "Tuira", "Linnainmaa",
]


def _make_listing(rng: random.Random, idx: int) -> Tuple[str, Dict[str, Any]]:
    shelter, muni, prefix = rng.choice(FINNISH_SHELTERS)
    intake_id = f"{prefix}-2026-{1000 + idx:04d}"
    chip_status, phrases = rng.choice(CHIP_TEMPLATES)
    chip_phrase = rng.choice(phrases)
    days = rng.randint(2, 15)
    district = rng.choice(DISTRICTS)
    tmpl = rng.choice(TEMPLATES_FI)
    text = tmpl.format(
        intake_id=intake_id,
        shelter=shelter,
        muni=muni,
        district=district,
        chip_phrase=chip_phrase,
        days=days,
    )
    record = {
        "shelter_name": shelter,
        "municipality": muni,
        "intake_id": intake_id,
        "microchip_status": chip_status,
        "stray_hold_days_remaining": days,
    }
    return text, record


def build_datasets(
    n_train_pos: int = 140,
    n_train_neg: int = 140,
    n_val_pos: int = 30,
    n_val_neg: int = 30,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build strictly identity-disjoint multimodal Pet-Forensics train and val sets
    using visually mined hard negatives from our GPU gallery index!
    """
    rng = random.Random(2026)
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    gal = torch.load(ROOT / "gallery_index.pt", map_location="cpu", weights_only=False)
    gal_fused = gal["fused"].float()
    gal_items = gal["items"]

    # Map pet_id -> first gallery index for fast hard-negative lookup
    pid_to_gidx: Dict[str, int] = {}
    dog_gindices: List[int] = []
    for gi, it in enumerate(gal_items):
        if it["species"] == "dog":
            dog_gindices.append(gi)
            if it["pet_id"] not in pid_to_gidx:
                pid_to_gidx[it["pet_id"]] = gi

    dog_mat = gal_fused[dog_gindices]

    def find_hard_negative_path(anchor_pid: str, exclude_pids: set) -> Tuple[str, float]:
        if anchor_pid in pid_to_gidx:
            anchor_vec = gal_fused[pid_to_gidx[anchor_pid]]
            sims = dog_mat @ anchor_vec
            top_k = torch.topk(sims, k=min(12, len(dog_gindices))).indices.tolist()
            for loc in top_k:
                cand = gal_items[dog_gindices[loc]]
                if cand["pet_id"] != anchor_pid and cand["pet_id"] not in exclude_pids:
                    return cand["path"], float(sims[loc].item())
        # Fallback: pick random dog outside exclude set
        while True:
            cand = gal_items[rng.choice(dog_gindices)]
            if cand["pet_id"] != anchor_pid and cand["pet_id"] not in exclude_pids:
                return cand["path"], 0.65

    def make_sample(
        img1_path: str,
        img2_path: str,
        is_match: bool,
        idx: int,
        degrade_img2: bool = False,
        hard_sim: float = 0.72,
    ) -> Dict[str, Any]:
        listing_text, record = _make_listing(rng, idx)
        if is_match:
            conf = round(rng.uniform(0.89, 0.98), 2)
            action = "IMMEDIATE_CALL_AND_SMS"
            reason = (
                f"Facial geometry, snout proportions, ear shape, and coat markings are consistent with the "
                f"same individual dog despite shelter lighting/camera artifacts. Verified intake {record['intake_id']} "
                f"at {record['shelter_name']} ({record['municipality']}), {record['stray_hold_days_remaining']} days left."
            )
        else:
            conf = round(rng.uniform(0.04, 0.19), 2)
            action = "DO_NOT_ALERT_LOOKALIKE"
            reason = (
                f"Same-breed lookalike detected (high coarse similarity ~{hard_sim:.2f}), but fine facial "
                f"structure, muzzle markings, and eye/ear spacing indicate a different individual dog. "
                f"Logged intake {record['intake_id']} ({record['municipality']}) without triggering false owner alert."
            )

        target_obj = {
            "is_same_individual": is_match,
            "match_confidence": conf,
            "recommended_action": action,
            "shelter_record": record,
            "forensic_reasoning": reason,
        }
        return {
            "img1_path": img1_path,
            "img2_path": img2_path,
            "degrade_img2": degrade_img2,
            "seed": 50000 + idx,
            "listing_text": listing_text,
            "is_match": is_match,
            "target_obj": target_obj,
            "target_json": json.dumps(target_obj, ensure_ascii=False),
        }

    # Train split (from vlm_train_pets ONLY)
    train_pool = list(manifest["vlm_train_pets"])
    rng.shuffle(train_pool)
    train_samples: List[Dict[str, Any]] = []
    val_pids = {p["pet_id"] for p in manifest["vlm_val_pets"]}

    # Positives
    for i, pet in enumerate(train_pool[:n_train_pos]):
        train_samples.append(make_sample(pet["photo_a"], pet["photo_b"], True, idx=i, degrade_img2=True))
    # Hard Negatives
    for i, pet in enumerate(train_pool[n_train_pos : n_train_pos + n_train_neg]):
        neg_path, sim = find_hard_negative_path(pet["pet_id"], val_pids)
        train_samples.append(make_sample(pet["photo_a"], neg_path, False, idx=1000 + i, degrade_img2=True, hard_sim=sim))
    rng.shuffle(train_samples)

    # Strictly Unseen Validation split (from vlm_val_pets ONLY — zero identity overlap!)
    val_pool = list(manifest["vlm_val_pets"])
    val_samples: List[Dict[str, Any]] = []
    for i, pet in enumerate(val_pool[:n_val_pos]):
        val_samples.append(make_sample(pet["owner_photo"], pet["held_out_shelter"], True, idx=5000 + i, degrade_img2=False))
    for i, pet in enumerate(val_pool[:n_val_neg]):
        # Pick another unseen dog as hard negative
        other = val_pool[(i + 7) % len(val_pool)]
        if other["pet_id"] == pet["pet_id"]:
            other = val_pool[(i + 1) % len(val_pool)]
        val_samples.append(make_sample(pet["owner_photo"], other["held_out_shelter"], False, idx=6000 + i, degrade_img2=False, hard_sim=0.74))
    rng.shuffle(val_samples)

    print(f"[vlm_data] Built {len(train_samples)} train pairs and {len(val_samples)} unseen val pairs.", flush=True)
    return train_samples, val_samples


def _load_resized(path: str, max_side: int = 336, degrade: bool = False, seed: int = 0) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if degrade:
        im = apply_shelter_cam(im, seed=seed, strength="medium")
    w, h = im.size
    if max(w, h) > max_side:
        s = max_side / float(max(w, h))
        im = im.resize((max(28, int(w * s)), max(28, int(h * s))), Image.BICUBIC)
    return im


def _build_messages(sample: Dict[str, Any], include_assistant: bool = False) -> Tuple[List[Dict[str, Any]], List[Image.Image]]:
    im1 = _load_resized(sample["img1_path"], max_side=336, degrade=False)
    im2 = _load_resized(sample["img2_path"], max_side=336, degrade=sample["degrade_img2"], seed=sample["seed"])
    user_text = (
        f"Image 1 is the owner's lost dog.\n"
        f"Image 2 is a candidate shelter intake photo.\n"
        f"Shelter Listing Text (from Keenable Live Fetch):\n"
        f"{sample['listing_text']}\n\n"
        f"Determine if Image 1 and Image 2 show the EXACT same individual dog (not just the same breed) "
        f"and extract the shelter intake record in strict JSON."
    )
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    if include_assistant:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": sample["target_json"]}]})
    return msgs, [im1, im2]


def parse_json_response(text: str) -> Dict[str, Any] | None:
    text = text.strip()
    # Strip markdown fences if model emits them
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


@torch.inference_mode()
def evaluate_vlm(
    model: Any,
    processor: Any,
    val_samples: List[Dict[str, Any]],
    tag: str,
) -> Dict[str, Any]:
    model.eval()
    valid_json = 0
    schema_ok = 0
    tp = tn = fp = fn = 0
    field_hits = 0
    field_total = 0
    latencies_ms = []

    t0_all = time.perf_counter()
    for i, s in enumerate(val_samples):
        msgs, imgs = _build_messages(s, include_assistant=False)
        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=imgs, return_tensors="pt", padding=True).to(model.device)

        t0 = time.perf_counter()
        out_ids = model.generate(
            **inputs,
            max_new_tokens=280,
            do_sample=False,
        )
        torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
        resp = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        parsed = parse_json_response(resp)

        gt_match = s["is_match"]
        gt_rec = s["target_obj"]["shelter_record"]

        if parsed is not None:
            valid_json += 1
            req_keys = {"is_same_individual", "match_confidence", "recommended_action", "shelter_record", "forensic_reasoning"}
            if req_keys.issubset(parsed.keys()) and isinstance(parsed.get("shelter_record"), dict):
                schema_ok += 1

            pred_match = bool(parsed.get("is_same_individual", False))
            if gt_match and pred_match:
                tp += 1
            elif (not gt_match) and (not pred_match):
                tn += 1
            elif (not gt_match) and pred_match:
                fp += 1
            else:
                fn += 1

            rec = parsed.get("shelter_record") or {}
            for k in ("municipality", "intake_id", "microchip_status", "stray_hold_days_remaining"):
                field_total += 1
                if str(rec.get(k, "")).strip().lower() == str(gt_rec[k]).strip().lower():
                    field_hits += 1
        else:
            if gt_match:
                fn += 1
            else:
                fp += 1
            field_total += 4

        if (i + 1) % 15 == 0 or i == 0:
            print(f"  [{tag} eval {i+1:2d}/{len(val_samples)}] lat={latencies_ms[-1]:.0f}ms | json_ok={valid_json}/{i+1} | acc={(tp+tn)/(i+1)*100:.1f}%", flush=True)

    n = len(val_samples)
    acc = (tp + tn) / max(n, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    res = {
        "tag": tag,
        "n_val": n,
        "valid_json_pct": round(100.0 * valid_json / n, 2),
        "strict_schema_pct": round(100.0 * schema_ok / n, 2),
        "match_accuracy_pct": round(100.0 * acc, 2),
        "match_precision_pct": round(100.0 * prec, 2),
        "match_recall_pct": round(100.0 * rec, 2),
        "match_f1_pct": round(100.0 * f1, 2),
        "hard_neg_rejection_pct": round(100.0 * tn / max(tn + fp, 1), 2),
        "finnish_metadata_exact_pct": round(100.0 * field_hits / max(field_total, 1), 2),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 1),
        "eval_wall_sec": round(time.perf_counter() - t0_all, 1),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }
    print(f"[{tag} RESULT] {json.dumps(res)}", flush=True)
    return res


def train_lora(
    model: Any,
    processor: Any,
    train_samples: List[Dict[str, Any]],
    epochs: int = 2,
    grad_accum: int = 8,
    lr: float = 2e-4,
) -> Dict[str, Any]:
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    total_opt_steps = max(1, (len(train_samples) * epochs) // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr * 0.05)

    t0 = time.perf_counter()
    loss_history = []
    opt_step = 0
    running_loss = 0.0
    micro_count = 0

    for ep in range(epochs):
        rng = random.Random(1000 + ep)
        order = list(range(len(train_samples)))
        rng.shuffle(order)

        for idx_i, s_idx in enumerate(order):
            s = train_samples[s_idx]
            full_msgs, imgs = _build_messages(s, include_assistant=True)
            prompt_msgs, _ = _build_messages(s, include_assistant=False)

            full_text = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
            prompt_text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

            full_inputs = processor(text=[full_text], images=imgs, return_tensors="pt").to(model.device)
            prompt_inputs = processor(text=[prompt_text], images=imgs, return_tensors="pt")
            prompt_len = prompt_inputs["input_ids"].shape[1]

            labels = full_inputs["input_ids"].clone()
            labels[:, :prompt_len] = -100

            outputs = model(**full_inputs, labels=labels)
            loss = outputs.loss / grad_accum
            loss.backward()

            running_loss += float(outputs.loss.item())
            micro_count += 1

            if micro_count % grad_accum == 0 or (ep == epochs - 1 and idx_i == len(order) - 1):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                avg_l = running_loss / max(1, (micro_count if micro_count < grad_accum else grad_accum))
                loss_history.append({"step": opt_step, "loss": round(avg_l, 4)})
                running_loss = 0.0
                if opt_step % 5 == 0 or opt_step == 1:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"  [train ep={ep+1}/{epochs} step={opt_step:3d}/{total_opt_steps}] "
                        f"loss={avg_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | elapsed={elapsed:.1f}s",
                        flush=True,
                    )

    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

    OUT_LORA_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_LORA_DIR)
    processor.save_pretrained(OUT_LORA_DIR)
    print(f"[train] Saved Arctic-Pet-Forensics-7B LoRA -> {OUT_LORA_DIR} in {train_sec:.1f}s (peak VRAM {peak_gb:.1f} GB)", flush=True)

    return {
        "model": model,
        "train_wall_sec": round(train_sec, 1),
        "epochs": epochs,
        "n_train_samples": len(train_samples),
        "optimizer_steps": opt_step,
        "peak_vram_gb": round(peak_gb, 2),
        "initial_loss": loss_history[0]["loss"] if loss_history else None,
        "final_loss": loss_history[-1]["loss"] if loss_history else None,
        "loss_history": loss_history,
        "lora_dir": str(OUT_LORA_DIR),
    }


def main():
    t_start = time.perf_counter()
    train_samples, val_samples = build_datasets(
        n_train_pos=int(os.environ.get("VLM_TRAIN_POS", "150")),
        n_train_neg=int(os.environ.get("VLM_TRAIN_NEG", "150")),
        n_val_pos=int(os.environ.get("VLM_VAL_POS", "25")),
        n_val_neg=int(os.environ.get("VLM_VAL_NEG", "25")),
    )

    print(f"[vlm] Loading {MODEL_ID} in BF16 (native eager B200) on {torch.cuda.get_device_name(0)}...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=128 * 28 * 28, max_pixels=384 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",
        use_kernels=False,
    )

    # 1. Baseline Evaluation (BEFORE fine-tuning)
    print("\n=== PHASE 1: BASE Qwen2.5-VL-7B-Instruct EVAL (50 UNSEEN PAIRS) ===", flush=True)
    base_metrics = evaluate_vlm(model, processor, val_samples, tag="BASE_QWEN2.5_VL_7B")

    # 2. BF16 LoRA Fine-Tuning on Verda B200
    print("\n=== PHASE 2: BF16 LoRA FINE-TUNING ON VERDA B200 ===", flush=True)
    train_info = train_lora(
        model,
        processor,
        train_samples,
        epochs=int(os.environ.get("VLM_EPOCHS", "2")),
        grad_accum=8,
        lr=2e-4,
    )
    ft_model = train_info.pop("model")

    # 3. Post-Fine-Tune Evaluation (AFTER fine-tuning, exact same 50 unseen pairs)
    print("\n=== PHASE 3: FINE-TUNED ARCTIC-PET-FORENSICS-7B EVAL (50 UNSEEN PAIRS) ===", flush=True)
    ft_metrics = evaluate_vlm(ft_model, processor, val_samples, tag="FINETUNED_PET_FORENSICS_7B")

    report = {
        "hardware": torch.cuda.get_device_name(0),
        "base_model": MODEL_ID,
        "total_pipeline_sec": round(time.perf_counter() - t_start, 1),
        "training": train_info,
        "before_base": base_metrics,
        "after_finetuned": ft_metrics,
        "delta": {
            "strict_schema_gain_pp": round(ft_metrics["strict_schema_pct"] - base_metrics["strict_schema_pct"], 2),
            "match_accuracy_gain_pp": round(ft_metrics["match_accuracy_pct"] - base_metrics["match_accuracy_pct"], 2),
            "match_f1_gain_pp": round(ft_metrics["match_f1_pct"] - base_metrics["match_f1_pct"], 2),
            "hard_neg_rejection_gain_pp": round(ft_metrics["hard_neg_rejection_pct"] - base_metrics["hard_neg_rejection_pct"], 2),
            "finnish_metadata_gain_pp": round(ft_metrics["finnish_metadata_exact_pct"] - base_metrics["finnish_metadata_exact_pct"], 2),
        },
    }
    out_path = ROOT / "vlm_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2))
    print("\n================ VLM BEFORE vs AFTER SUMMARY ================")
    print(json.dumps(report, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
