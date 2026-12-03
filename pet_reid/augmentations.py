"""
Shelter-Cam Domain Augmentations for Individual Pet Re-Identification.

Simulates real-world animal shelter intake photography:
- Kennel / crate metallic bars occluding part of the pet
- Harsh greenish/yellow fluorescent shelter lighting & overhead flash glare
- Low-resolution intake webcam / phone JPEG degradation, motion blur & ISO noise
- Explicitly avoids horizontal flipping by default to preserve asymmetric biometric
  markings (ear notches, cheek blazes, unilateral spots).
"""

from __future__ import annotations

import io
import math
import random
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


class ShelterKennelBars:
    """Draws semi-realistic vertical or cross-grid kennel bars across the image."""

    def __init__(self, p: float = 0.40, severity: float = 1.0):
        self.p = p
        self.severity = severity

    def __call__(self, img: Image.Image, rng: Optional[random.Random] = None) -> Image.Image:
        r = rng or random
        if r.random() > self.p:
            return img

        w, h = img.size
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # Bar spacing & thickness scaled to image width
        n_bars = r.randint(2, 5)
        bar_w = max(2, int(w * r.uniform(0.015, 0.045) * self.severity))
        color_val = r.randint(15, 75)
        alpha = r.randint(165, 235)
        bar_color = (color_val, color_val, color_val + r.randint(0, 12), alpha)
        highlight = (min(255, color_val + 70), min(255, color_val + 70), min(255, color_val + 75), alpha // 2)

        step = w / (n_bars + 1)
        offset = r.uniform(-0.35, 0.35) * step
        tilt = r.uniform(-0.08, 0.08) * w

        for i in range(1, n_bars + 1):
            x_top = int(i * step + offset)
            x_bot = int(x_top + tilt)
            draw.line([(x_top, 0), (x_bot, h)], fill=bar_color, width=bar_w)
            # Metallic specular edge
            if bar_w >= 4:
                draw.line([(x_top + bar_w // 3, 0), (x_bot + bar_w // 3, h)], fill=highlight, width=max(1, bar_w // 4))

        # 40% chance of horizontal cross-wire (wire crate / chain-link)
        if r.random() < 0.45:
            n_h = r.randint(1, 3)
            h_step = h / (n_h + 1)
            h_w = max(2, bar_w // 2)
            for j in range(1, n_h + 1):
                y = int(j * h_step + r.uniform(-0.2, 0.2) * h_step)
                draw.line([(0, y), (w, y + int(tilt * 0.4))], fill=bar_color, width=h_w)

        # Out-of-focus foreground kennel bar blur
        blur_r = r.uniform(0.6, 2.2)
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=blur_r))
        return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


class ShelterFluorescentCast:
    """Simulates harsh shelter fluorescent lighting, dim shadows, or camera flash glare."""

    def __init__(self, p: float = 0.55):
        self.p = p

    def __call__(self, img: Image.Image, rng: Optional[random.Random] = None) -> Image.Image:
        r = rng or random
        if r.random() > self.p:
            return img

        arr = np.asarray(img, dtype=np.float32) / 255.0
        h, w, _ = arr.shape

        # Choose shelter lighting profile
        profile = r.choice(["fluorescent_green", "warm_sodium", "cold_led", "dim_shelter"])
        if profile == "fluorescent_green":
            gains = np.array([r.uniform(0.88, 1.0), r.uniform(1.03, 1.16), r.uniform(0.82, 0.96)], dtype=np.float32)
        elif profile == "warm_sodium":
            gains = np.array([r.uniform(1.06, 1.20), r.uniform(0.95, 1.06), r.uniform(0.72, 0.88)], dtype=np.float32)
        elif profile == "cold_led":
            gains = np.array([r.uniform(0.82, 0.94), r.uniform(0.94, 1.04), r.uniform(1.06, 1.20)], dtype=np.float32)
        else:
            gains = np.array([r.uniform(0.62, 0.82)] * 3, dtype=np.float32)

        arr = arr * gains[None, None, :]

        # Subtle vignette or overhead flash hotspot
        if r.random() < 0.5:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cx = r.uniform(0.2, 0.8) * w
            cy = r.uniform(0.1, 0.6) * h
            dist2 = ((xx - cx) / max(w, 1)) ** 2 + ((yy - cy) / max(h, 1)) ** 2
            if r.random() < 0.5:
                # Overhead flash glare
                glare = r.uniform(0.12, 0.30) * np.exp(-dist2 / r.uniform(0.08, 0.25))
                arr = arr + glare[:, :, None]
            else:
                # Dim kennel corner vignette
                vig = 1.0 - r.uniform(0.20, 0.45) * np.clip(dist2 * 1.4, 0.0, 1.0)
                arr = arr * vig[:, :, None]

        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        out = Image.fromarray(arr)

        if r.random() < 0.4:
            out = ImageEnhance.Contrast(out).enhance(r.uniform(0.75, 1.30))
        return out


class IntakeCameraDegrade:
    """Simulates low-res webcam / compressed social-media shelter intake photo."""

    def __init__(self, p: float = 0.50):
        self.p = p

    def __call__(self, img: Image.Image, rng: Optional[random.Random] = None) -> Image.Image:
        r = rng or random
        if r.random() > self.p:
            return img

        w, h = img.size

        # 1. Resolution drop (tiny web thumbnail / cropped security cam)
        if r.random() < 0.70:
            scale = r.uniform(0.28, 0.65)
            nw, nh = max(64, int(w * scale)), max(64, int(h * scale))
            img = img.resize((nw, nh), Image.BILINEAR).resize((w, h), Image.BILINEAR)

        # 2. Motion / focus blur
        if r.random() < 0.55:
            img = img.filter(ImageFilter.GaussianBlur(radius=r.uniform(0.5, 1.8)))

        # 3. Sensor ISO noise
        if r.random() < 0.50:
            arr = np.asarray(img, dtype=np.float32)
            # Use numpy RNG derived from rng so deterministic eval is 100% reproducible
            np_rng = np.random.default_rng(r.randint(0, 2**31 - 1))
            sigma = r.uniform(4.0, 14.0)
            arr = np.clip(arr + np_rng.normal(0.0, sigma, arr.shape), 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)

        # 4. Harsh JPEG compression (Facebook / shelter CMS thumbnail)
        if r.random() < 0.75:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=r.randint(22, 58))
            buf.seek(0)
            img = Image.open(buf).convert("RGB")

        return img


class ShelterCamAugment:
    """Combined realistic shelter-intake camera augmentation pipeline."""

    def __init__(self, p_bars: float = 0.35, p_light: float = 0.55, p_degrade: float = 0.45):
        self.bars = ShelterKennelBars(p=p_bars)
        self.light = ShelterFluorescentCast(p=p_light)
        self.degrade = IntakeCameraDegrade(p=p_degrade)

    def __call__(self, img: Image.Image) -> Image.Image:
        img = self.light(img)
        img = self.bars(img)
        img = self.degrade(img)
        return img


def apply_deterministic_shelter_cam(img: Image.Image, seed: int) -> Image.Image:
    """
    Deterministic shelter-cam degradation for reproducible Before/After benchmarking.
    Always applies realistic lighting shift + intake degradation, and kennel bars on 65% of samples.
    """
    rng = random.Random(seed)
    w, h = img.size

    # Slight off-center framing / crop like a hurried shelter intake photo
    crop_frac = rng.uniform(0.82, 0.96)
    cw, ch = int(w * crop_frac), int(h * crop_frac)
    x0 = rng.randint(0, max(0, w - cw))
    y0 = rng.randint(0, max(0, h - ch))
    img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BICUBIC)

    # Slight camera tilt
    angle = rng.uniform(-12.0, 12.0)
    if abs(angle) > 2.0:
        img = img.rotate(angle, resample=Image.BICUBIC, expand=False)

    img = ShelterFluorescentCast(p=0.90)(img, rng=rng)
    img = ShelterKennelBars(p=0.65, severity=1.0)(img, rng=rng)
    img = IntakeCameraDegrade(p=0.95)(img, rng=rng)
    return img
