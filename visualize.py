# -*- coding: utf-8 -*-
"""
Utilidades de visualizacion para vision_model en Pillow + NumPy.

Incluye:
  - Paleta de colores RGB de alto contraste para las 5 clases del modelo.
  - Dibujado de cajas delimitadoras con etiquetas legibles.
  - Generacion de cuadricula 2x2 con los mapas de activacion P3/8, P4/16 y P5/32.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import unicodedata

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from postprocess import CLASS_NAMES_ES

__all__ = (
    "CLASS_PALETTE",
    "draw_detections",
    "save_feature_maps",
)

# Paleta RGB dedicada a las 5 clases: persona, carro, camion, autobus, telefono celular
CLASS_PALETTE: tuple[tuple[int, int, int], ...] = (
    (4, 42, 255),      # 0: persona
    (0, 223, 183),     # 1: carro
    (252, 109, 47),    # 2: camion
    (255, 111, 221),   # 3: autobus
    (162, 255, 11),    # 4: telefono celular
)

_INFERNO_STOPS = np.array(
    [
        [0, 0, 4],
        [40, 11, 84],
        [101, 21, 110],
        [159, 42, 99],
        [212, 72, 66],
        [245, 125, 21],
        [250, 193, 39],
        [252, 255, 164],
    ],
    dtype=np.float32,
)

_SYSTEM_FONTS = (
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
)


def _ascii_fallback(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _load_font(size: int) -> tuple[ImageFont.ImageFont | ImageFont.FreeTypeFont, bool]:
    """Carga una fuente TTF Unicode del sistema o cae en la integrada de Pillow."""
    for font_path in _SYSTEM_FONTS:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=size), True
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size), False
    except TypeError:
        return ImageFont.load_default(), False


def _text_color_for_bg(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Elige azul oscuro (#111f68) o blanco (#ffffff) segun la luminancia del fondo."""
    luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return (17, 31, 104) if luma > 150 else (255, 255, 255)


def _apply_inferno_colormap(norm_map: np.ndarray) -> np.ndarray:
    """Mapea una matriz 2D en [0, 1] a una imagen RGB uint8 estilo Inferno."""
    flat = np.clip(norm_map, 0.0, 1.0) * (len(_INFERNO_STOPS) - 1)
    idx0 = np.floor(flat).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, len(_INFERNO_STOPS) - 1)
    frac = (flat - idx0)[..., None]
    rgb = (1.0 - frac) * _INFERNO_STOPS[idx0] + frac * _INFERNO_STOPS[idx1]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def draw_detections(
    image_rgb: np.ndarray,
    detections: torch.Tensor | np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES_ES,
) -> Image.Image:
    """Dibuja cajas delimitadoras y etiquetas de confianza sobre una imagen RGB."""
    pil_img = Image.fromarray(image_rgb.copy()).convert("RGB")
    draw = ImageDraw.Draw(pil_img)

    if isinstance(detections, torch.Tensor):
        dets = detections.detach().cpu().numpy()
    else:
        dets = np.asarray(detections)

    h, w = image_rgb.shape[:2]
    lw = max(round(max(h, w) * 0.003), 2)
    font_size = max(round(max(h, w) * 0.018), 12)
    font, supports_unicode = _load_font(font_size)

    for row in dets:
        x1, y1, x2, y2, conf, cls_id_f = row[:6]
        cls_id = int(cls_id_f)
        color = CLASS_PALETTE[cls_id % len(CLASS_PALETTE)]
        txt_color = _text_color_for_bg(color)

        name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"cls_{cls_id}"
        label = f"{name} {conf:.2f}"
        if not supports_unicode:
            label = _ascii_fallback(label)

        draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)

        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = max(2, lw)
        outside = y1 - th - 2 * pad >= 0
        box_y1 = y1 - th - 2 * pad if outside else y1
        box_y2 = y1 if outside else y1 + th + 2 * pad
        draw.rectangle([x1, box_y1, x1 + tw + 2 * pad, box_y2], fill=color)
        draw.text((x1 + pad, box_y1 + pad - tb[1]), label, fill=txt_color, font=font)

    return pil_img


def save_feature_maps(
    padded_rgb: np.ndarray,
    feats: list[torch.Tensor] | tuple[torch.Tensor, ...],
    output_path: str | Path,
) -> Path:
    """Genera y guarda una cuadricula 2x2 comparando la entrada y los mapas P3, P4, P5."""
    panel_w, panel_h = 400, 400
    header_h = 34
    gap = 12

    scale_titles = [
        "P3/8 - Alta res. (obj. pequenos)",
        "P4/16 - Media res. (obj. medianos)",
        "P5/32 - Baja res. (obj. grandes)",
    ]

    panels: list[tuple[str, Image.Image]] = [
        (
            f"Entrada Letterbox ({padded_rgb.shape[1]}x{padded_rgb.shape[0]})",
            Image.fromarray(padded_rgb).convert("RGB").resize((panel_w, panel_h), Image.Resampling.BILINEAR),
        )
    ]

    for idx, feat in enumerate(feats[:3]):
        f_single = feat[0].detach().float().cpu()  # (C, H, W)
        c, fh, fw = f_single.shape
        energy = f_single.abs().mean(dim=0).numpy()
        emin, emax = float(energy.min()), float(energy.max())
        span = emax - emin
        norm = (energy - emin) / span if span > 1e-12 else np.zeros_like(energy)
        heat_rgb = _apply_inferno_colormap(norm)
        heat_img = Image.fromarray(heat_rgb).resize((panel_w, panel_h), Image.Resampling.NEAREST)
        base_title = scale_titles[idx] if idx < len(scale_titles) else f"Nivel {idx}"
        panels.append((f"{base_title} [{c}x{fh}x{fw}]", heat_img))

    canvas_w = gap * 3 + panel_w * 2
    canvas_h = gap * 3 + (header_h + panel_h) * 2
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(22, 24, 30))
    draw = ImageDraw.Draw(canvas)
    font, supports_unicode = _load_font(14)

    for i, (title, img) in enumerate(panels):
        row, col = divmod(i, 2)
        x0 = gap + col * (panel_w + gap)
        y0 = gap + row * (header_h + panel_h + gap)
        draw.rectangle([x0, y0, x0 + panel_w, y0 + header_h], fill=(38, 42, 54))
        header_text = title if supports_unicode else _ascii_fallback(title)
        draw.text((x0 + 10, y0 + 8), header_text, fill=(235, 240, 250), font=font)
        canvas.paste(img, (x0, y0 + header_h))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out
