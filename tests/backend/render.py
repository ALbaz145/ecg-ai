"""Render de imágenes ECG **sintéticas** con cuadrícula estándar (T17a).

Dibuja una señal single-lead sobre "papel" ECG estándar
(25 mm/s, 10 mm/mV, cuadrícula fina de 1 mm y gruesa de 5 mm) con PIL.
Todo es sintético: no se usa ``data/`` ni datos de pacientes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

#: Avance del papel estándar (mm/s).
MM_PER_S = 25.0
#: Sensibilidad del papel estándar (mm/mV).
MM_PER_MV = 10.0

FINE_GRID_COLOR = (255, 195, 195)  # cuadrícula fina (rosa claro)
BOLD_GRID_COLOR = (245, 150, 150)  # cada 5 mm
TRACE_COLOR = (30, 60, 160)  # traza azul oscura
BACKGROUND = (255, 255, 255)


def render_ecg_image(
    signal: list[float] | np.ndarray,
    sample_rate_hz: float,
    path: Path,
    *,
    px_per_mm: int = 10,
    height_mm: float = 60.0,
    margin_mm: float = 5.0,
    trace_width: int = 2,
) -> Path:
    """Renderiza ``signal`` (mV) sobre papel ECG estándar y guarda PNG.

    Args:
        signal: muestras en mV (una muestra = ``1/sample_rate_hz`` s).
        sample_rate_hz: fs de ``signal``.
        path: destino PNG (se crean los directorios padre).
        px_per_mm: píxeles por mm (10 → 250 Hz en el digitalizador).
        height_mm: alto del área de trazado en mm.
        margin_mm: margen blanco alrededor del área de trazado.
        trace_width: grosor de la traza en píxeles.

    Returns:
        La ruta escrita.
    """
    sig = np.asarray(signal, dtype=np.float64)
    duration_s = sig.size / sample_rate_hz
    width_mm = duration_s * MM_PER_S
    margin_px = round(margin_mm * px_per_mm)
    width_px = round(width_mm * px_per_mm)
    height_px = round(height_mm * px_per_mm)
    canvas_w = width_px + 2 * margin_px
    canvas_h = height_px + 2 * margin_px
    baseline_y = margin_px + height_px / 2.0

    img = Image.new("RGB", (canvas_w, canvas_h), BACKGROUND)
    draw = ImageDraw.Draw(img)

    # Cuadrícula: fina cada 1 mm, gruesa cada 5 mm.
    for i in range(width_px // px_per_mm + 1):
        x = margin_px + i * px_per_mm
        color = BOLD_GRID_COLOR if i % 5 == 0 else FINE_GRID_COLOR
        draw.line([(x, margin_px), (x, margin_px + height_px)], fill=color, width=1)
    for i in range(height_px // px_per_mm + 1):
        y = margin_px + i * px_per_mm
        color = BOLD_GRID_COLOR if i % 5 == 0 else FINE_GRID_COLOR
        draw.line([(margin_px, y), (margin_px + width_px, y)], fill=color, width=1)

    # Traza: una muestra por píxel de columna (coherente con 25 mm/s).
    xs = np.arange(width_px + 1)
    idx = xs * sample_rate_hz / (px_per_mm * MM_PER_S)
    mv = np.interp(idx, np.arange(sig.size), sig)
    ys = baseline_y - mv * MM_PER_MV * px_per_mm
    ys = np.clip(ys, 0, canvas_h - 1)
    points = [(margin_px + int(x), float(y)) for x, y in zip(xs, ys)]
    draw.line(points, fill=TRACE_COLOR, width=trace_width, joint="curve")

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def add_shadow(img_path: Path, out_path: Path, factor: float = 0.94) -> Path:
    """Oscurece levemente la imagen (simula sombra/iluminación de foto)."""
    with Image.open(img_path) as img:
        arr = np.asarray(img).astype(np.float64) * factor
        shadow = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
        shadow.save(out_path, format="PNG")
    return out_path
