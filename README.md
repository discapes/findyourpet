# Find your pet

**Live at [findyourpet.now](https://findyourpet.now)**

When a dog or cat goes missing in Finland, municipal shelters hold the animal for 15 days and post found-animal photos across dozens of fragmented shelter websites, municipal pages, and lost-and-found boards.

**Find your pet** watches all of them 24/7:
- **Owner experience (€0 for owners):** Upload one photo, describe your pet and where it was last seen, and watch a live agent feed scan nearby shelters, compare individuals visually, and surface the shelter listing and phone number the moment a match appears.
- **Keenable Search, Monitors & Live Fetch:** Discovers local shelter sources near the last-seen location, watches them on a 10-minute interval via webhooks, and extracts fresh structured listings (`max_age_hours: 0`).
- **3-Tier Fine-Tuned Biometric Re-ID on Verda GPU:**
  1. `Arctic-Pet-ReID` (`pet_reid/`): DINOv2-Large contrastively fine-tuned on 8× H100 with shelter-camera augmentations (`98.7%` Top-1 overall; `99.8%` cats / `97.4%` dogs).
  2. `Per-Pet Micro-Fine-Tuning` (`pet_micro_finetune/`): On-demand PyTorch gradient descent (`~0.67 s` on Verda NVIDIA B200) against hard same-species lookalikes (`96.0%` Recall@1, `0.34%` FPR).
  3. `Arctic-Pet-Forensics-7B`: LoRA fine-tuned `Qwen2.5-VL-7B-Instruct` for bilingual Finnish/Swedish shelter record extraction & multimodal verification.
- **CREEM B2B2C Billing:** Pet insurers, microchip registries, and GPS-collar brands purchase search credit packs (`€500 / 100 searches`) via CREEM Checkout and Customer Credits; owners never pay.

---

## Repository Layout

```text
app/                 # Cohesive FastAPI + SQLite + SSE web app (served at findyourpet.now)
pet_micro_finetune/  # Verda B200 inference server, 0.67s micro-finetuner, VLM forensics, CREEM & Keenable clients
pet_reid/            # Global contrastive DINOv2-Large Pet Re-ID training & benchmark charts
mascot/              # Animated SVG + GSAP dog & cat mascot and early UI prototype
pitch/               # Integrated 8-slide pitch deck (also built into app/ via shortcut `P`)
```

## Running the Web App Locally

```bash
cd app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8792
```

Open `http://localhost:8792` (press `P` anytime to toggle the integrated pitch deck).

## Open-Source Models, APIs & Datasets Credited

- [Keenable](https://keenable.ai/) — Semantic web search, live fetch, and 10-minute page monitors
- [CREEM](https://creem.io/) — Merchant of Record, checkout, webhooks, and Customer Credits ledger
- [Verda Cloud](https://verda.com/) — NVIDIA 8× H100 SXM5 training & NVIDIA B200 live inference
- `facebook/dinov2-large` (Meta AI, Apache 2.0)
- `google/siglip-so400m-patch14-384` (Google, Apache 2.0)
- `Qwen/Qwen2.5-VL-7B-Instruct` (Alibaba Qwen Team, Apache 2.0)
- `dimidagd/DogFaceNet_large` & Wikimedia Commons CC0 sample assets (see `mascot/assets/CREDITS.md`)
