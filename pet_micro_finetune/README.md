# Arctic Pet Radar — On-Demand Per-Pet Micro-Fine-Tuning & Pet-Forensics VLM

Built at **NS27 Arctic Express Hackathon** on **Verda Cloud (`1× NVIDIA B200 SXM6 180GB`, `FIN-03`)** with **CREEM** and **Keenable**.

## What Makes This Special

Instead of running generic zero-shot image search (which confuses every golden retriever or tabby cat and spams grieving owners with false positives), **Arctic Pet Radar** connects **CREEM → Verda B200 → Keenable** into a sub-second live ML training loop:

1. **CREEM B2B2C Partner Billing (Pet Insurers Pay, Owners Pay €0):**
   Pet insurers (Agria, If, LähiTapiola) purchase Search Credit Packs through **CREEM** Checkout. When a policyholder reports a lost pet, we debit 1 partner credit via CREEM's idempotent Customer Credits Ledger.
2. **Stage 1 — On-Demand Per-Pet Micro-Fine-Tuning on Verda B200 (`669.5 ms` mean):**
   The credit debit immediately triggers **real PyTorch gradient descent on the Verda NVIDIA B200**:
   - Generates 36 realistic **Shelter-Cam** views (kennel bars, fluorescent lighting cast, motion blur, JPEG artifacts) of the owner's uploaded photos.
   - Extracts dual-backbone BF16 embeddings (`DINOv2-Large` + `SigLIP-SO400M-Patch14-384`).
   - Mines Top-160 hardest same-species lookalikes directly from B200 HBM3e in `<0.5 ms`.
   - Trains a custom `835 KB` `PerPetIdentityAdapter` (90 AdamW steps) in **`251 ms`** (`669.5 ms` end-to-end = **89.6 custom neural models trained per minute** on 1× B200).
   - Scans 2,289+ shelter photos in **`0.45 ms`** (`>5.0M photos/sec`).
3. **Keenable Live Shelter Discovery & Zero-Lag Fetch:**
   Discovers municipal Finnish shelter intake pages (`POST /v1/search`) and live-fetches them with `retrieval.max_age_hours: 0` + JSON Schema extraction (`POST /v1/fetch`).
4. **Stage 2 — Fine-Tuned `Qwen2.5-VL-7B` Pet-Forensics LoRA (`177.5 s` BF16 LoRA on B200):**
   Inspects `[Lost Pet Photo] + [Candidate Shelter Intake Photo] + [Raw Finnish/Swedish Listing]` and outputs strict forensic JSON (100% schema valid, 100% Finnish metadata accuracy, 96% match recall on unseen dogs) before placing the owner alert.

## Verified Benchmarks (Strict Zero-Leakage)

- **Per-Pet Micro-Fine-Tuning** ([`benchmarks/micro_benchmark.json`](benchmarks/micro_benchmark.json)):
  100 unseen Shelter-Cam lost dogs vs. 2,289 strictly unseen future shelter dogs:
  - Recall@1: `68.0%` (DINOv2-L) / `17.0%` (SigLIP) → **`96.0%`** (+28 pp)
  - Hard-50 ROC-AUC: `0.9014` → **`0.9982`**
  - False Positive Rate @ 95% TPR: `54.66%` → **`0.34%`** (**160× reduction**)
  - Mean Per-Pet Fine-Tune Latency: **`669.5 ms`** | Shelter Scan: **`0.45 ms`**
- **Pet-Forensics VLM LoRA** ([`benchmarks/vlm_benchmark.json`](benchmarks/vlm_benchmark.json)):
  50 strictly unseen pairs (Base `Qwen2.5-VL-7B-Instruct` → Fine-Tuned `Arctic-Pet-Forensics-7B`):
  - Strict JSON Schema: `0.0%` → **`100.0%`**
  - Finnish/Swedish Shelter Metadata Exact Extraction: `11.5%` → **`100.0%`**
  - Individual Match Accuracy / F1 / Recall: `18.0% / 0.0% / 0.0%` → **`82.0% / 84.2% / 96.0%`**

## Live Demo & API (Running on Verda NVIDIA B200)

- **Web Dashboard:** `http://31.22.104.58:8000`
- **API Docs (OpenAPI):** `http://31.22.104.58:8000/docs`
- **End-to-End Verification Script:** `python3 scripts/e2e_verify.py http://31.22.104.58:8000`
- **Verda Tech Challenge Process Log:** [`VERDA_PROCESS.md`](VERDA_PROCESS.md)

## Open-Source Models & Datasets Credited

- `facebook/dinov2-large` (Meta AI, Apache 2.0)
- `google/siglip-so400m-patch14-384` (Google, Apache 2.0)
- `Qwen/Qwen2.5-VL-7B-Instruct` (Alibaba Qwen Team, Apache 2.0)
- `dimidagd/DogFaceNet_large` (HuggingFace public individual dog dataset)
