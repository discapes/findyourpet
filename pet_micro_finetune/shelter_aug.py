"""
Realistic "Shelter-Cam" image augmentations for Per-Pet Micro-Fine-Tuning
and evaluation. Simulates municipal animal shelter intake photography:
  - Vertical / grid kennel bar occlusions
  - Green/yellow overhead fluorescent lighting cast
  - Motion blur & phone camera defocus
  - Harsh flash glare / dim kennel shadows
  - Aggressive JPEG thumbnail recompression (Facebook / shelter websites)
  - Mild perspective / crop / lighting jitter (preserving unique markings)
"""

from __future__ import annotations

import io
import random
from typing import List

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def add_kennel_bars(img: Image.Image, rng: random.Random) -> Image.Image:
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    bar_color = rng.choice([
        (28, 30, 34, rng.randint(150, 215)),
        (75, 80, 88, rng.randint(135, 195)),
        (15, 15, 18, rng.randint(165, 225)),
    ])
    n_bars = rng.randint(2, 5)
    bar_w = max(2, int(w * rng.uniform(0.015, 0.038)))
    spacing = w / (n_bars + 1)
    offset = rng.uniform(-0.2, 0.2) * spacing

    for i in range(1, n_bars + 1):
        x = int(i * spacing + offset)
        draw.rectangle([x - bar_w // 2, 0, x + bar_w // 2, h], fill=bar_color)

    if rng.random() < 0.45:
        n_h = rng.randint(1, 3)
        h_spacing = h / (n_h + 1)
        bar_h = max(2, int(h * rng.uniform(0.012, 0.028)))
        for j in range(1, n_h + 1):
            y = int(j * h_spacing + rng.uniform(-0.15, 0.15) * h_spacing)
            draw.rectangle([0, y - bar_h // 2, w, y + bar_h // 2], fill=bar_color)

    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def add_fluorescent_cast(img: Image.Image, rng: random.Random) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    cast_type = rng.choice(["green_fluor", "warm_sodium", "cold_led", "dim_kennel"])
    if cast_type == "green_fluor":
        scales = np.array([rng.uniform(0.86, 0.96), rng.uniform(1.03, 1.14), rng.uniform(0.84, 0.95)])
    elif cast_type == "warm_sodium":
        scales = np.array([rng.uniform(1.05, 1.16), rng.uniform(0.98, 1.06), rng.uniform(0.76, 0.88)])
    elif cast_type == "cold_led":
        scales = np.array([rng.uniform(0.86, 0.95), rng.uniform(0.95, 1.03), rng.uniform(1.06, 1.16)])
    else:
        scales = np.array([rng.uniform(0.68, 0.82)] * 3)
    arr = np.clip(arr * scales[None, None, :], 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def add_jpeg_artifacts(img: Image.Image, rng: random.Random) -> Image.Image:
    buf = io.BytesIO()
    q = rng.randint(24, 58)
    # Optional downscale-upscale to simulate low-res shelter upload
    if rng.random() < 0.55:
        w, h = img.size
        factor = rng.uniform(0.45, 0.78)
        small = img.resize((max(48, int(w * factor)), max(48, int(h * factor))), Image.BILINEAR)
        img = small.resize((w, h), Image.BILINEAR)
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def random_crop_and_tilt(img: Image.Image, rng: random.Random) -> Image.Image:
    w, h = img.size
    scale = rng.uniform(0.74, 0.96)
    cw, ch = int(w * scale), int(h * scale)
    x0 = rng.randint(0, max(0, w - cw))
    y0 = rng.randint(0, max(0, h - ch))
    img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BICUBIC)
    angle = rng.uniform(-14.0, 14.0)
    if abs(angle) > 2.0:
        img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=(42, 44, 46))
    return img


def apply_shelter_cam(img: Image.Image, seed: int | None = None, strength: str = "medium") -> Image.Image:
    """Apply deterministic (if seed provided) or stochastic shelter-intake degradation."""
    rng = random.Random(seed)
    out = img.convert("RGB")

    # 1. Crop / mild camera tilt
    if rng.random() < 0.85:
        out = random_crop_and_tilt(out, rng)

    # 2. Horizontal flip only at low prob so asymmetric facial/ear markings stay discriminative
    if rng.random() < 0.20:
        out = out.transpose(Image.FLIP_LEFT_RIGHT)

    # 3. Lighting / fluorescent cast
    if rng.random() < (0.90 if strength == "heavy" else 0.75):
        out = add_fluorescent_cast(out, rng)
    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.75, 1.22))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.80, 1.25))
    out = ImageEnhance.Color(out).enhance(rng.uniform(0.75, 1.18))

    # 4. Kennel bars occlusion
    bar_prob = 0.55 if strength == "heavy" else 0.40
    if rng.random() < bar_prob:
        out = add_kennel_bars(out, rng)

    # 5. Blur / sensor noise
    if rng.random() < 0.45:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.6, 1.8)))

    if rng.random() < 0.40:
        arr = np.asarray(out, dtype=np.float32)
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, rng.uniform(4.0, 11.0), arr.shape)
        out = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))

    # 6. JPEG compression
    if rng.random() < 0.85:
        out = add_jpeg_artifacts(out, rng)

    return out


def generate_shelter_views(
    owner_images: List[Image.Image],
    n_views: int = 36,
    seed: int = 42,
) -> List[Image.Image]:
    """Generate clean + Shelter-Cam augmented views from 1-5 owner photos."""
    rng = random.Random(seed)
    views: List[Image.Image] = []
    # Always include the original clean photos + mild crops
    for img in owner_images:
        rgb = img.convert("RGB")
        views.append(rgb)
        views.append(random_crop_and_tilt(rgb, rng))

    while len(views) < n_views:
        src = owner_images[len(views) % len(owner_images)]
        strength = "heavy" if (len(views) % 3 == 0) else "medium"
        views.append(apply_shelter_cam(src, seed=rng.randint(0, 2**31 - 1), strength=strength))

    return views[:n_views]
