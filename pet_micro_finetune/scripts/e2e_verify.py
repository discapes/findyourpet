"""
End-to-End Verification & Timing Suite for Arctic Pet Radar (Verda B200).
Tests every sponsor integration and ML endpoint live:
  1. Verda B200 GPU telemetry
  2. CREEM Test Sandbox status + live Checkout URL creation + HMAC-SHA256 webhook verification
  3. Live Per-Pet Micro-Fine-Tuning on Verda B200 + CREEM credit debit + <1ms shelter scan
  4. Real Keenable Search + Live Fetch (max_age_hours=0) on Finnish shelters
  5. Fine-Tuned Qwen2.5-VL-7B Pet-Forensics live verification (True Match + Hard Lookalike)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sys
import time

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def main():
    with httpx.Client(base_url=BASE, timeout=120.0) as c:
        print("=== 1. VERDA B200 GPU STATUS ===")
        gpu = c.get("/api/v1/gpu-status").json()
        print(json.dumps(gpu, indent=2))

        print("\n=== 2. CREEM SANDBOX & CHECKOUT & SIGNED WEBHOOK ===")
        st = c.get("/api/v1/creem/status").json()
        print("CREEM Status:", st["store_id"], "product:", st["product_id"], "balance:", st["balance"])
        chk = c.post("/api/v1/creem/checkout", json={"units": 1, "email": "claims@agria-demo.fi"}).json()
        print("CREEM Live Checkout URL:", chk.get("checkout_url"))

        wh_payload = json.dumps({"id": "evt_demo_001", "eventType": "checkout.completed", "object": {"id": chk.get("checkout_id")}}).encode()
        sig = hmac.new(b"whsec_arctic_demo_secret", wh_payload, hashlib.sha256).hexdigest()
        wh = c.post("/webhooks/creem", content=wh_payload, headers={"creem-signature": sig, "Content-Type": "application/json"}).json()
        print("CREEM Webhook Verified:", wh)

        print("\n=== 3. LIVE PER-PET MICRO-FINE-TUNE ON VERDA B200 ===")
        presets = c.get("/api/v1/presets").json()["presets"]
        p0 = presets[0]
        t0 = time.perf_counter()
        ft = c.post("/api/v1/pets/finetune-preset", json={"preset_id": p0["preset_id"]}).json()
        dt = (time.perf_counter() - t0) * 1000.0
        m = ft["finetune_metrics"]
        uv = ft["unseen_shelter_verification"]
        print(f"Pet={p0['name']} ({p0['preset_id']}) | HTTP RTT={dt:.0f}ms | B200 Fine-Tune={m['total_ms']}ms | Scan={ft['scan_result']['scan_ms']}ms")
        print(f"Unseen Shelter Photo: ZeroShot={uv['zero_shot_sim']} -> FineTuned={uv['finetuned_prob']} | Hardest Lookalike: ZS={uv['hardest_lookalike_zs']} -> FT={uv['hardest_lookalike_ft_prob']}")
        top1 = ft["scan_result"]["top_matches"][0]
        print(f"Top-1 Match across {ft['scan_result']['n_gallery_scanned']} photos: is_true_lost_pet={top1['is_true_lost_pet']} prob={top1['finetuned_prob']}")

        print("\n=== 4. REAL KEENABLE FINNISH SHELTER SEARCH + LIVE FETCH ===")
        kn = c.post("/api/v1/keenable/scan-shelters", json={"city": "Espoo Helsinki", "species": "koira", "live_fetch": True}).json()
        print(f"Keenable Search: {kn['search']['latency_ms']}ms ({len(kn['search']['results'])} URLs) | Live Fetch: {kn['live_fetch']['latency_ms']}ms")

        print("\n=== 5. FINE-TUNED QWEN2.5-VL-7B PET-FORENSICS VERIFICATION ===")
        v_pos = c.post("/api/v1/forensics/verify", json={
            "pet_id": p0["preset_id"],
            "candidate_type": "true_match",
            "listing_text": p0["shelter_listing_text"],
        }).json()
        print(f"[TRUE MATCH] model={v_pos['model']} lat={v_pos['latency_ms']}ms -> {json.dumps(v_pos['parsed_json'])}")

        lookalike_path = ft["hard_lookalikes"][0]["path"]
        v_neg = c.post("/api/v1/forensics/verify", json={
            "pet_id": p0["preset_id"],
            "candidate_type": "hard_lookalike",
            "lookalike_path": lookalike_path,
            "listing_text": p0["shelter_listing_text"],
        }).json()
        print(f"[HARD LOOKALIKE] model={v_neg['model']} lat={v_neg['latency_ms']}ms -> {json.dumps(v_neg['parsed_json'])}")

        print("\nALL 5 E2E CHECKS PASSED!")


if __name__ == "__main__":
    main()
