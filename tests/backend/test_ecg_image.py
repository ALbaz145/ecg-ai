"""Pruebas del digitalizador imagen→señal (``app/ecg_image.py``, T17a).

Todas las imágenes son **sintéticas**: se generan con
``tests/backend/render.py`` sobre papel ECG estándar (25 mm/s,
10 mm/mV) en ``tmp_path``. No hay red ni ``data/`` (puede no existir
en CI), solo señales ECG-like programáticas
(``tests/backend/synthetic.py``).

**Umbral de fidelidad (0,90)**: la correlación de Pearson con
condiciones limpias ronda 0,98-0,99 (se pierde solo por cuantificación
a píxel: ±0,5 px ≈ ±0,05 mV a 10 px/mm, y por el redondeo de ``fs``).
Fijar 0,90 deja margen para ruido/sombra leve y, a la vez, sigue
descartando digitalizaciones fallidas (un ``fs`` equivocado o una traza
desalineada de decenas de muestras baja la correlación por debajo de
0,5). El valor está exportado como ``FIDELITY_THRESHOLD`` para que
T17b/QA reutilicen el mismo criterio.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from app.ecg_image import (
    FIDELITY_THRESHOLD,
    ImageDigitizationError,
    digitize_image,
    fidelity_correlation,
)
from PIL import Image, ImageDraw

from tests.backend.render import (
    BACKGROUND,
    BOLD_GRID_COLOR,
    FINE_GRID_COLOR,
    add_shadow,
    render_ecg_image,
)
from tests.backend.synthetic import synthetic_ecg


def _clean_signal(fs: int = 250, duration_s: float = 5.0) -> list[float]:
    """Señal ECG-like limpia (sin ruido ni deriva) a ``fs`` conocido."""
    return synthetic_ecg(
        sample_rate_hz=fs,
        duration_s=duration_s,
        noise_sigma_mv=0.0,
        baseline_wander_mv=0.0,
    )


# ---------------------------------------------------------------------------
# Camino feliz: fidelidad, calibración y unidades
# ---------------------------------------------------------------------------


def test_fidelidad_en_condiciones_limpias_supera_umbral(tmp_path: Path) -> None:
    """AC #80-1: render limpio → correlación ≥ 0,90 (esperada ≥ 0,97)."""
    fs = 250
    sig = _clean_signal(fs)
    img = render_ecg_image(sig, fs, tmp_path / "limpia.png", px_per_mm=10)

    out = digitize_image(img)

    corr = fidelity_correlation(sig, out.signal)
    assert corr >= FIDELITY_THRESHOLD, f"fidelidad {corr:.3f} < {FIDELITY_THRESHOLD}"
    # Margen observado en la práctica: el umbral no está al filo.
    assert corr >= 0.97


def test_inferencia_de_sample_rate_coherente_con_el_papel(tmp_path: Path) -> None:
    """AC #80-2: 10 px/mm sobre papel de 25 mm/s → 250 Hz inferido."""
    fs = 250
    sig = _clean_signal(fs)
    img = render_ecg_image(sig, fs, tmp_path / "fs.png", px_per_mm=10)

    out = digitize_image(img)

    assert out.sample_rate_hz == 250
    assert out.inferred_sample_rate_hz == pytest.approx(250.0)
    assert out.px_per_mm == pytest.approx(10.0)
    # Duración conservada: ~5 s de señal renderizada.
    assert len(out.signal) / out.sample_rate_hz == pytest.approx(5.0, abs=0.05)


def test_inferencia_de_sample_rate_en_otra_resolucion(tmp_path: Path) -> None:
    """8 px/mm → 8 · 25 = 200 Hz (la calibración sigue al papel)."""
    fs = 200
    sig = _clean_signal(fs)
    img = render_ecg_image(sig, fs, tmp_path / "fs200.png", px_per_mm=8)

    out = digitize_image(img)

    assert out.px_per_mm == pytest.approx(8.0)
    assert out.sample_rate_hz == 200
    assert fidelity_correlation(sig, out.signal) >= FIDELITY_THRESHOLD


def test_sample_rate_explicito_resamplea(tmp_path: Path) -> None:
    """``sample_rate_hz`` explícito (alternativa documentada) → resample."""
    fs = 250
    sig = _clean_signal(fs)
    img = render_ecg_image(sig, fs, tmp_path / "resample.png", px_per_mm=10)

    out = digitize_image(img, sample_rate_hz=125)

    assert out.sample_rate_hz == 125
    assert len(out.signal) / 125 == pytest.approx(5.0, abs=0.1)
    assert fidelity_correlation(sig, out.signal) >= FIDELITY_THRESHOLD


def test_amplitud_en_mv_calibrada(tmp_path: Path) -> None:
    """AC #80-2: 10 mm/mV → el pico R recuperado ≈ 1,0 mV."""
    fs = 250
    sig = _clean_signal(fs)
    img = render_ecg_image(sig, fs, tmp_path / "mv.png", px_per_mm=10)

    out = digitize_image(img)

    assert max(out.signal) == pytest.approx(max(sig), abs=0.15)
    assert min(out.signal) == pytest.approx(min(sig), abs=0.15)


def test_acepta_bytes_y_ruta_indistintamente(tmp_path: Path) -> None:
    """La interfaz admite ``bytes`` (upload futuro T17b) y ``Path``."""
    fs = 250
    sig = _clean_signal(fs)
    img = render_ecg_image(sig, fs, tmp_path / "bytes.png", px_per_mm=10)

    desde_ruta = digitize_image(img)
    desde_bytes = digitize_image(img.read_bytes())

    assert desde_bytes.signal == pytest.approx(desde_ruta.signal, abs=1e-9)
    assert desde_bytes.sample_rate_hz == desde_ruta.sample_rate_hz


def test_formato_jpeg_también_se_digitaliza(tmp_path: Path) -> None:
    """Formatos más allá de PNG (jpg es válido en #79-AC4)."""
    fs = 250
    sig = _clean_signal(fs)
    png = render_ecg_image(sig, fs, tmp_path / "foto.png", px_per_mm=10)
    jpg = tmp_path / "foto.jpg"
    with Image.open(png) as img:
        img.convert("RGB").save(jpg, format="JPEG", quality=92)

    out = digitize_image(jpg)

    assert fidelity_correlation(sig, out.signal) >= FIDELITY_THRESHOLD


# ---------------------------------------------------------------------------
# Condiciones degradadas: ruido y sombra
# ---------------------------------------------------------------------------


def test_fidelidad_con_ruido_del_papel(tmp_path: Path) -> None:
    """Con ruido/derva razonables se mantiene el umbral de 0,90."""
    fs = 250
    sig = synthetic_ecg(
        sample_rate_hz=fs,
        duration_s=5.0,
        noise_sigma_mv=0.03,
        baseline_wander_mv=0.02,
        seed=7,
    )
    img = render_ecg_image(sig, fs, tmp_path / "ruido.png", px_per_mm=10)

    out = digitize_image(img)

    assert fidelity_correlation(sig, out.signal) >= FIDELITY_THRESHOLD


def test_fidelidad_con_sombra_sobre_el_papel(tmp_path: Path) -> None:
    """Sombra suave (iluminación desigual de foto) no rompe la extracción."""
    fs = 250
    sig = _clean_signal(fs)
    png = render_ecg_image(sig, fs, tmp_path / "sombra_base.png", px_per_mm=10)
    shadowed = add_shadow(png, tmp_path / "sombra.png", factor=0.94)

    out = digitize_image(shadowed)

    assert fidelity_correlation(sig, out.signal) >= FIDELITY_THRESHOLD


# ---------------------------------------------------------------------------
# Métrica de fidelidad (función reutilizable)
# ---------------------------------------------------------------------------


def test_fidelidad_identica_es_uno() -> None:
    sig = _clean_signal(fs=250, duration_s=2.0)
    assert fidelity_correlation(sig, sig) == pytest.approx(1.0)


def test_fidelidad_con_longitudes_distintas() -> None:
    """Interpola la referencia si los fs difieren (250 vs 125 Hz)."""
    sig = _clean_signal(fs=250, duration_s=4.0)
    rec = np.interp(
        np.linspace(0.0, 1.0, len(sig) // 2),
        np.linspace(0.0, 1.0, len(sig)),
        sig,
    )
    assert fidelity_correlation(sig, rec.tolist()) >= FIDELITY_THRESHOLD


def test_fidelidad_detecta_reconstrucción_desfasada() -> None:
    """La métrica discrimina: 100 muestras de desfase (400 ms) < 0,90."""
    sig = _clean_signal(fs=250, duration_s=4.0)
    desfasada = np.roll(np.asarray(sig), 100).tolist()
    assert fidelity_correlation(sig, desfasada) < FIDELITY_THRESHOLD


def test_fidelidad_senal_constante_es_cero() -> None:
    """Sin varianza no hay relación lineal medible → 0,0 (documentado)."""
    sig = _clean_signal(fs=250, duration_s=2.0)
    assert fidelity_correlation(sig, [1.0] * len(sig)) == 0.0


def test_fidelidad_requiere_dos_muestras() -> None:
    with pytest.raises(ValueError, match="al menos 2 muestras"):
        fidelity_correlation([1.0], [1.0])


# ---------------------------------------------------------------------------
# Errores de dominio (T17b → HTTP 422)
# ---------------------------------------------------------------------------


def test_imagen_corrupta_lanza_imagen_ilegible(tmp_path: Path) -> None:
    with pytest.raises(ImageDigitizationError) as exc:
        digitize_image(b"esto no es una imagen")
    assert exc.value.motivo == "imagen_ilegible"
    assert exc.value.mensaje


def test_archivo_inexistente_lanza_imagen_ilegible(tmp_path: Path) -> None:
    with pytest.raises(ImageDigitizationError) as exc:
        digitize_image(tmp_path / "no-existe.png")
    assert exc.value.motivo == "imagen_ilegible"


def test_imagen_en_blanco_lanza_sin_cuadricula(tmp_path: Path) -> None:
    """Un PNG válido sin cuadrícula no es un invento: error tipado."""
    blank = tmp_path / "blanco.png"
    Image.new("RGB", (600, 400), (255, 255, 255)).save(blank)

    with pytest.raises(ImageDigitizationError) as exc:
        digitize_image(blank)
    assert exc.value.motivo == "sin_cuadrícula"


def test_imagen_demasiada_pequena_lanza_imagen_ilegible(tmp_path: Path) -> None:
    tiny = tmp_path / "pequena.png"
    Image.new("RGB", (20, 20), (255, 255, 255)).save(tiny)

    with pytest.raises(ImageDigitizationError) as exc:
        digitize_image(tiny)
    assert exc.value.motivo == "imagen_ilegible"


def test_solo_cuadricula_sin_traza_lanza_traza_invalida(tmp_path: Path) -> None:
    """Papel con cuadrícula pero sin traza: nada que digitalizar."""
    img = Image.new("RGB", (1300, 700), BACKGROUND)
    draw = ImageDraw.Draw(img)
    for i in range(126):
        x = 50 + i * 10
        color = BOLD_GRID_COLOR if i % 5 == 0 else FINE_GRID_COLOR
        draw.line([(x, 50), (x, 640)], fill=color, width=1)
    for i in range(60):
        y = 50 + i * 10
        color = BOLD_GRID_COLOR if i % 5 == 0 else FINE_GRID_COLOR
        draw.line([(50, y), (1300, y)], fill=color, width=1)
    path = tmp_path / "solo-cuadricula.png"
    img.save(path)

    with pytest.raises(ImageDigitizationError) as exc:
        digitize_image(path)
    assert exc.value.motivo == "traza_invalida"


def test_dos_trazas_lanza_traza_multiple(tmp_path: Path) -> None:
    """AC #80-1 (single-lead): dos trazas → rechazo tipado, no un resultado."""
    fs = 250
    sig = _clean_signal(fs)
    img_path = render_ecg_image(sig, fs, tmp_path / "doble.png", px_per_mm=10)
    with Image.open(img_path) as img:
        draw = ImageDraw.Draw(img)
        segunda = [
            (50 + i, 200 + 30 * np.sin(i / 15.0)) for i in range(1250)
        ]
        draw.line(segunda, fill=(30, 60, 160), width=2)
        doble = tmp_path / "doble-traza.png"
        img.save(doble)

    with pytest.raises(ImageDigitizationError) as exc:
        digitize_image(doble)
    assert exc.value.motivo == "traza_multiple"


def test_sample_rate_no_positivo_es_value_error(tmp_path: Path) -> None:
    """``sample_rate_hz`` inválido es error de programación, no de dominio."""
    fs = 250
    sig = _clean_signal(fs, duration_s=1.0)
    img = render_ecg_image(sig, fs, tmp_path / "valor.png", px_per_mm=10)

    with pytest.raises(ValueError, match="positivo"):
        digitize_image(img, sample_rate_hz=0)


def test_errores_de_dominio_llevan_atributos_para_t17b() -> None:
    """Los motivos/atributos son estables para el mapeo 422 de T17b."""
    err = ImageDigitizationError("sin_cuadrícula", "detalle")
    assert err.motivo == "sin_cuadrícula"
    assert err.mensaje == "detalle"
    assert str(err) == "detalle"
