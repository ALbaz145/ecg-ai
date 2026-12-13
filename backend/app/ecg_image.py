"""Digitalizador de imagen ECG single-lead → señal (T17a, issue #80).

Convierte una **foto o escaneo** de una tira de ECG impresa en papel
con la cuadrícula estándar (25 mm/s, 10 mm/mV) en una señal numérica
muestreada, para reutilizar después el pipeline existente
(``app/signal.py`` → modelo). No analiza la imagen con un clasificador
(Opción B descartada por el cliente, issue #79).

Algoritmo (solo Pillow + OpenCV + numpy):

1. **Decodificación** (Pillow) a escala de grises; bytes/archivo
   corrupto → :class:`ImageDigitizationError` motivo
   ``imagen_ilegible``.
2. **Máscara de tinta** con umbral adaptativo de OpenCV
   (``adaptiveThreshold``): tolerante a sombras y a la deriva de
   iluminación de una foto.
3. **Cuadrícula**: perfil de tinta por filas/columnas + autocorrelación
   para estimar el espaciado fino (1 mm). Sin periodicidad clara →
   motivo ``sin_cuadrícula``.
4. **Calibración**: ``px_per_mm`` → ``fs_crudo = px_per_mm x 25 Hz``
   (papel estándar 25 mm/s; cada columna de píxel dura
   ``1 / (25 · px_per_mm)`` s). El ``sample_rate_hz`` de salida es el
   inferido redondeado, o el que pida el llamador (ver
   :func:`digitize_image`).
5. **Traza**: por columna, tramos de tinta ajenos a las líneas de
   cuadrícula, con seguimiento del punto más cercano al anterior
   (rechaza manchas sueltas) e interpolación de huecos. Dos trazas
   paralelas → ``traza_multiple``; sin traza utilizable →
   ``traza_invalida``.
6. **Conversión píxeles → mV** con 10 mm/mV (línea base = mediana de
   la traza, no hay etiquetas en el papel) y resample lineal opcional.

Límites conocidos (resumidos en ``backend/README.md``):

- **Single-lead**: una sola traza por imagen (AC de #79).
- Requiere la cuadrícula fina (1 mm) visible y el papel ocupando
  casi toda la imagen (sin marcos/bordes oscuros dominantes).
- Sin etiquetas del papel, el 0 mV absoluto no es recuperable: se
  referencia a la mediana de la traza.
- La traza debe medir ≥ 2 px de grosor y el salto entre columnas se
  acota a ~60 px (subida de QRS, slew ≤ 150 mV/s) para no saltar a
  manchas ajenas.

Errores de dominio: T17b traduce cada motivo a HTTP 422.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

#: Velocidad de avance del papel estándar (mm/s).
MM_PER_S = 25.0
#: Sensibilidad del papel estándar (mm/mV).
MM_PER_MV = 10.0
#: Espaciado mínimo aceptable de la cuadrícula (px por mm).
MIN_PX_PER_MM = 3.0
#: Grosor mínimo de la traza en píxeles (tramos de pura cuadrícula
#: y ruido suelto se descartan antes).
MIN_RUN_PX = 2
#: Umbral de fidelidad (Pearson) en condiciones limpias — ver
#: :func:`fidelity_correlation`.
FIDELITY_THRESHOLD = 0.90

Motivo = Literal[
    "imagen_ilegible",
    "sin_cuadrícula",
    "traza_multiple",
    "traza_invalida",
]


class ImageDigitizationError(Exception):
    """Error de dominio del digitalizador de imágenes ECG.

    Atributos:
        motivo: código estable para T17b (``imagen_ilegible``,
            ``sin_cuadrícula``, ``traza_multiple`` o
            ``traza_invalida``).
        mensaje: descripción legible (para el 422).
    """

    def __init__(self, motivo: Motivo, mensaje: str) -> None:
        super().__init__(mensaje)
        self.motivo: Motivo = motivo
        self.mensaje: str = mensaje


@dataclass(frozen=True)
class DigitizedSignal:
    """Señal extraída de una imagen de ECG single-lead.

    Atributos:
        signal: muestras en **mV**, una por columna de píxel del área
            de trazado (resampleadas a ``sample_rate_hz`` si hizo falta).
        sample_rate_hz: frecuencia de muestreo de salida (entera).
        px_per_mm: calibración inferida de la cuadrícula (píxeles/mm).
        inferred_sample_rate_hz: ``fs`` crudo por columna de píxel
            (``px_per_mm x 25``), antes del redondeo/resample.
    """

    signal: list[float]
    sample_rate_hz: int
    px_per_mm: float
    inferred_sample_rate_hz: float


def _decode_gray(image: bytes | Path) -> np.ndarray:
    """Decodifica la imagen a escala de grises (uint8) o falla tipado."""
    try:
        if isinstance(image, (bytes, bytearray, memoryview)):
            source: str | io.BytesIO = io.BytesIO(bytes(image))
        else:
            source = str(Path(image))
        with Image.open(source) as img:
            img.load()  # decodifica ya: detecta archivos truncados
            gray = np.asarray(img.convert("L"), dtype=np.uint8)
    except Exception as exc:
        raise ImageDigitizationError(
            "imagen_ilegible",
            f"No se pudo decodificar la imagen: {exc}",
        ) from exc
    if gray.ndim != 2 or min(gray.shape) < 30:
        raise ImageDigitizationError(
            "imagen_ilegible",
            f"Imagen demasiado pequeña o vacía: forma {tuple(gray.shape)}.",
        )
    return gray


def _ink_mask(gray: np.ndarray) -> np.ndarray:
    """Máscara booleana de tinta (papel + cuadrícula + traza).

    Umbral adaptativo gaussiano: cada píxel se compara con la media de
    su vecindario, así una sombra suave no convierte el fondo en
    "tinta".
    """
    height, width = gray.shape
    block = min(height, width) // 15
    block = max(31, min(block, 101))
    if block % 2 == 0:
        block += 1
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        8,
    )
    return thresh.astype(bool)


def _profile_spacing(profile: np.ndarray) -> float | None:
    """Espaciado periódico dominante del perfil (autocorrelación).

    Devuelve el primer pico significativo (el más corto: la cuadrícula
    fina de 1 mm, no la gruesa de 5 mm) o ``None`` si no hay
    periodicidad clara.
    """
    p = np.asarray(profile, dtype=np.float64)
    p = p - p.mean()
    if p.size < 16 or float(p.std()) < 1e-9:
        return None
    n = p.size
    ac = np.correlate(p, p, mode="full")[n - 1 :]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    lo = 3
    hi = n // 4
    if hi <= lo:
        return None
    segment = ac[lo : hi + 1]
    threshold = 0.30 * float(segment.max())
    for lag in range(lo, hi + 1):
        if ac[lag] < threshold:
            continue
        if ac[lag] < ac[lag - 1] or ac[lag] < ac[lag + 1]:
            continue
        # Periodicidad real: el segundo armónico también debe existir.
        if 2 * lag <= hi and ac[2 * lag] < 0.4 * ac[lag]:
            continue
        return float(lag)
    return None


def _row_fraction(ink: np.ndarray, x0: int, x1: int) -> np.ndarray:
    """Fracción de tinta por fila dentro de ``[x0, x1]``."""
    return ink[:, x0 : x1 + 1].mean(axis=1)


def _col_fraction(ink: np.ndarray, y0: int, y1: int) -> np.ndarray:
    """Fracción de tinta por columna dentro de ``[y0, y1]``."""
    return ink[y0 : y1 + 1, :].mean(axis=0)


def _dominant_lines(fraction: np.ndarray, relative: float = 0.5) -> np.ndarray:
    """Índices de filas/columnas que son líneas dominantes de tinta.

    Args:
        fraction: fracción de tinta por fila/columna.
        relative: fracción relativa al máximo. Las líneas de cuadrícula
            recorren todo el área (≈ 1,0), mientras que una fila con la
            base plana de la traza apenas llega a ~0,5; por eso la
            clasificación de cuadrícula usa ``relative=0.85``.
    """
    peak = float(fraction.max())
    if peak <= 0.0:
        return np.empty(0, dtype=np.int64)
    threshold = max(0.25, relative * peak)
    return np.flatnonzero(fraction >= threshold)


def _find_grid(ink: np.ndarray) -> tuple[slice, slice, float, float]:
    """Localiza el área de trazado y la calibración de la cuadrícula.

    Returns:
        ``(filas, columnas, espaciado_fila_px, px_per_mm)``.

    Raises:
        ImageDigitizationError: motivo ``sin_cuadrícula``.
    """
    width = ink.shape[1]
    rows = _dominant_lines(_row_fraction(ink, 0, width - 1))
    if rows.size < 3:
        raise ImageDigitizationError(
            "sin_cuadrícula",
            "No se detectaron líneas horizontales de cuadrícula.",
        )
    y0, y1 = int(rows[0]), int(rows[-1])

    cols = _dominant_lines(_col_fraction(ink, y0, y1))
    if cols.size < 3:
        raise ImageDigitizationError(
            "sin_cuadrícula",
            "No se detectaron líneas verticales de cuadrícula.",
        )
    x0, x1 = int(cols[0]), int(cols[-1])

    # Espaciado: perfil ya recortado al área de trazado.
    row_spacing = _profile_spacing(ink[y0 : y1 + 1, x0 : x1 + 1].mean(axis=1))
    col_spacing = _profile_spacing(ink[y0 : y1 + 1, x0 : x1 + 1].mean(axis=0))
    if row_spacing is None or col_spacing is None:
        raise ImageDigitizationError(
            "sin_cuadrícula",
            "La cuadrícula no es periódica (espaciado no detectable).",
        )
    if not 0.6 <= row_spacing / col_spacing <= 1.67:
        raise ImageDigitizationError(
            "sin_cuadrícula",
            f"Celdas no cuadradas: {row_spacing:.1f}x{col_spacing:.1f} px.",
        )
    px_per_mm = 0.5 * (row_spacing + col_spacing)
    if px_per_mm < MIN_PX_PER_MM:
        raise ImageDigitizationError(
            "sin_cuadrícula",
            f"Cuadrícula demasiado fina para calibrar: {px_per_mm:.1f} px/mm.",
        )
    if (y1 - y0) < 5 * row_spacing or (x1 - x0) < 5 * col_spacing:
        raise ImageDigitizationError(
            "sin_cuadrícula",
            "El área de trazado detectada es demasiado pequeña.",
        )
    return slice(y0, y1 + 1), slice(x0, x1 + 1), row_spacing, px_per_mm


def _runs(values: np.ndarray) -> list[tuple[int, int]]:
    """Tramos consecutivos de ``values`` (enteros ordenados) → ``(ini, fin)``."""
    if values.size == 0:
        return []
    splits = np.flatnonzero(np.diff(values) > 1)
    groups = np.split(values, splits + 1)
    return [(int(group[0]), int(group[-1])) for group in groups]


def _merge_runs(
    runs: list[tuple[int, int]],
    max_gap: float,
    min_len: int,
) -> list[tuple[float, float]]:
    """Une tramos separados por ≤ ``max_gap`` px (huecos de cuadrícula).

    Args:
        runs: pares ``(inicio, fin)`` en orden creciente.
        max_gap: separación máxima a fusionar.
        min_len: longitud mínima (en px) tras fusionar.

    Returns:
        Lista de ``(centroide, longitud)``.
    """
    merged: list[list[float]] = []
    for start, end in runs:
        if merged and start - merged[-1][1] <= max_gap:
            merged[-1][1] = float(end)
        else:
            merged.append([float(start), float(end)])
    return [
        (0.5 * (start + end), end - start + 1.0)
        for start, end in merged
        if end - start + 1.0 >= min_len
    ]


def _trace_runs(ys: np.ndarray, grid_rows: np.ndarray) -> list[tuple[float, float]]:
    """Tramos de tinta de una columna que **no** son "pura cuadrícula".

    Un tramo es cuadrícula si todos sus píxeles caen en filas con tinta
    dominante (línea horizontal): ahí la traza queda oculta debajo y no
    hay nada que recuperar (la columna se interpola después). Así una
    línea base plana apoyada sobre una línea de cuadrícula no se
    confunde con la cuadrícula ni secuestra el seguimiento.

    Los fragmentos separados por ≤ 1 px se fusionan (huecos de
    umbrales/anti-alias) y se descartan tramos < :data:`MIN_RUN_PX`
    (ruido suelto).
    """
    groups = _runs(ys)
    trace_groups = [g for g in groups if not grid_rows[g[0] : g[1] + 1].all()]
    return _merge_runs(trace_groups, 1.0, MIN_RUN_PX)


def _extract_trace(
    ink: np.ndarray,
    rows: slice,
    cols: slice,
    row_spacing: float,
) -> np.ndarray:
    """Extrae la coordenada ``y`` de la traza por columna (NaN = hueco).

    Por columna se descartan los tramos que son solo cuadrícula
    (:func:`_trace_runs`) y se sigue la traza eligiendo el tramo más
    cercano al de la columna anterior (máx. ``max_jump`` px), de modo
    que manchas aisladas y las propias líneas de cuadrícula no
    secuestran el seguimiento. Las columnas sin traza (columna de
    cuadrícula vertical, traza oculta, hueco) se interpolan al final.

    Raises:
        ImageDigitizationError: motivos ``traza_multiple`` y
            ``traza_invalida``.
    """
    height = ink.shape[0]
    # Líneas de cuadrícula = filas/columnas con tinta casi total dentro
    # del área de trazado (relative=0.85: la base plana de la traza no
    # llega a esa fracción y no debe confundirse con la cuadrícula).
    grid_rows = np.zeros(height, dtype=bool)
    grid_rows[
        _dominant_lines(_row_fraction(ink, cols.start, cols.stop - 1), relative=0.85)
    ] = True

    grid_cols = np.zeros(ink.shape[1], dtype=bool)
    grid_cols[
        _dominant_lines(_col_fraction(ink, rows.start, rows.stop - 1), relative=0.85)
    ] = True

    # Pendiente máxima fisiológica de la subida de QRS (slew ~150 mV/s):
    # Δy por columna = S · 10 mm/mV / (25 mm/s · px/mm) · px/mm = 0,4·S px,
    # independiente de la resolución → 60 px por columna.
    max_jump = max(2.0 * row_spacing, 60.0)

    y_trace: list[float] = []
    prev_y: float | None = None
    votes_multiple = 0
    analyzed = 0

    for x in range(cols.start, cols.stop):
        if grid_cols[x]:
            y_trace.append(np.nan)  # columna de cuadrícula: se interpola
            continue
        ys = np.flatnonzero(ink[rows, x]) + rows.start
        runs = _trace_runs(ys, grid_rows)
        if not runs:
            y_trace.append(np.nan)
            continue
        analyzed += 1
        centers = sorted(c for c, _ in runs)
        if len(centers) >= 2 and (centers[-1] - centers[0]) >= 2 * row_spacing:
            votes_multiple += 1
        if prev_y is None:
            chosen = max(runs, key=lambda r: r[1])[0]
        else:
            near = [c for c, _ in runs if abs(c - prev_y) <= max_jump]
            if not near:
                y_trace.append(np.nan)
                continue
            chosen = min(near, key=lambda c: abs(c - prev_y))
        y_trace.append(chosen)
        prev_y = chosen

    if analyzed > 0 and votes_multiple / analyzed > 0.20:
        raise ImageDigitizationError(
            "traza_multiple",
            "Se detectaron dos trazas paralelas; se espera una sola "
            "derivación por imagen.",
        )

    y_arr = np.asarray(y_trace, dtype=np.float64)
    valid = ~np.isnan(y_arr)
    if valid.sum() < 2 or valid.mean() < 0.5:
        raise ImageDigitizationError(
            "traza_invalida",
            "No se encontró una traza continua en la imagen "
            f"({int(valid.sum())} de {y_arr.size} columnas con tinta).",
        )
    idx = np.flatnonzero(valid)
    return np.interp(np.arange(y_arr.size), idx, y_arr[valid])


def digitize_image(
    image: bytes | Path,
    *,
    sample_rate_hz: int | None = None,
) -> DigitizedSignal:
    """Digitaliza una imagen de ECG single-lead a señal (mV).

    Args:
        image: bytes del archivo (jpg/png/webp…) o ruta ``Path``.
        sample_rate_hz: frecuencia de salida explícita. Si es ``None``
            (por defecto) se usa la **inferida de la cuadrícula**:
            ``round(px_per_mm x 25)`` con el papel estándar de 25 mm/s
            (p. ej. 10 px/mm → 250 Hz). Fijarla a mano es útil para
            alimentar el pipeline con el fs que espere el modelo; el
            valor inferido siempre queda en
            :attr:`DigitizedSignal.inferred_sample_rate_hz`.

    Returns:
        :class:`DigitizedSignal` con la señal en mV.

    Raises:
        ImageDigitizationError: ``imagen_ilegible`` (archivo corrupto o
            demasiado pequeño), ``sin_cuadrícula`` (no hay cuadrícula
            estándar calibrable), ``traza_multiple`` (más de una traza)
            o ``traza_invalida`` (no hay traza utilizable). T17b los
            traduce a HTTP 422.
        ValueError: ``sample_rate_hz`` no positivo (error de programación).
    """
    if sample_rate_hz is not None and sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz debe ser positivo.")

    gray = _decode_gray(image)
    ink = _ink_mask(gray)
    rows, cols, row_spacing, px_per_mm = _find_grid(ink)
    y = _extract_trace(ink, rows, cols, row_spacing)

    # Píxeles → mV: la mediana de la traza es el 0 mV de referencia.
    baseline = float(np.median(y))
    mv = (baseline - y) / (MM_PER_MV * px_per_mm)

    # Una muestra por columna de píxel → fs crudo = px/mm · 25 mm/s.
    inferred_fs = px_per_mm * MM_PER_S
    target_fs = round(inferred_fs) if sample_rate_hz is None else sample_rate_hz
    if target_fs != inferred_fs:
        n_out = max(2, round(mv.size * target_fs / inferred_fs))
        if n_out != mv.size:
            mv = np.interp(
                np.linspace(0.0, 1.0, n_out),
                np.linspace(0.0, 1.0, mv.size),
                mv,
            )
    return DigitizedSignal(
        signal=[float(v) for v in mv],
        sample_rate_hz=target_fs,
        px_per_mm=float(px_per_mm),
        inferred_sample_rate_hz=float(inferred_fs),
    )


def fidelity_correlation(
    reference: Sequence[float],
    recovered: Sequence[float],
    *,
    max_lag_fraction: float = 0.02,
) -> float:
    """Correlación de Pearson entre la señal de referencia y la recuperada.

    Métrica de fidelidad reutilizable (la usa este módulo en sus tests
    y T17a/QA como criterio objetivo). Manejabilidad:

    - Si las longitudes difieren (fs distintos o ligeramente distintos),
      la referencia se interpola linealmente sobre la línea de tiempo de
      la recuperada (ambas se normalizan a ``[0, 1]``).
    - Se admite un **desplazamiento temporal limitado** (±
      ``max_lag_fraction`` de las muestras, 2 % por defecto): la cuadrícula
      no garantiza que el primer píxel sea exactamente t=0. Es el máximo
      de Pearson en esa ventana, no una búsqueda libre (que inflaría la
      métrica).
    - Si alguna señal es constante, no hay relación lineal measurable:
      se devuelve ``0.0``.

    Returns:
        Pearson en ``[-1, 1]``. En condiciones limpias (imagen
        sintética sin ruido) se espera ≥ :data:`FIDELITY_THRESHOLD`
        (0,90): el umbral deja margen para cuantificación a píxel
        (±0,5 px ≈ ±0,05 mV a 10 px/mm) y ruido/sombra leve.
    """
    ref = np.asarray(reference, dtype=np.float64)
    rec = np.asarray(recovered, dtype=np.float64)
    if ref.size < 2 or rec.size < 2:
        raise ValueError("Se necesitan al menos 2 muestras por señal.")
    if ref.size != rec.size:
        ref = np.interp(np.linspace(0.0, 1.0, rec.size), np.linspace(0.0, 1.0, ref.size), ref)

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        if a.size < 8 or float(a.std()) == 0.0 or float(b.std()) == 0.0:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    max_lag = int(max_lag_fraction * rec.size)
    best = _pearson(ref, rec)
    for lag in range(1, max_lag + 1):
        best = max(best, _pearson(ref[lag:], rec[: rec.size - lag]))
        best = max(best, _pearson(ref[: rec.size - lag], rec[lag:]))
    return best
