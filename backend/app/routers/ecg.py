"""Router de ECG: análisis de señales y consulta de resultados."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Literal

from app.ecg_image import ImageDigitizationError, digitize_image
from app.pipeline import analyze_result, parse_csv_values, run_analysis
from app.repository import EcgRepository, get_repository
from app.schemas import (
    MAX_SAMPLE_RATE_HZ,
    MIN_SAMPLE_RATE_HZ,
    MIN_SIGNAL_SAMPLES,
    AnalysisResponse,
    AnalyzeRequest,
    ImageAnalysisResponse,
)
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from fastapi.encoders import jsonable_encoder
from pydantic import ValidationError

logger = logging.getLogger("ecg_ai.backend")

#: Tamaño máximo de archivo CSV aceptado (25 MB).
MAX_CSV_BYTES = 25_000_000

#: Tamaño máximo de archivo de imagen aceptado (25 MB, AC de #81).
MAX_IMAGE_BYTES = 25_000_000

#: Content-types de imagen admitidos por ``POST /ecg/analyze/image``.
IMAGE_CONTENT_TYPES = ("image/png", "image/jpeg", "image/webp")

#: Extensiones de archivo admitidas (coherentes con
#: :data:`IMAGE_CONTENT_TYPES`; ``image/jpg`` no es un MIME oficial).
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")

router = APIRouter(tags=["ecg"])


def _detalle_digitalizacion(exc: ImageDigitizationError) -> str:
    """Convierte un error de dominio del digitalizador en un 422 legible.

    El ``detail`` siempre incluye el ``motivo`` estable de T17a para
    que el llamador pueda discriminar el caso.

    **D-1 (QA de T17a)**: con JPEG de baja calidad (p. ej. calidad
    ≤ 45) el digitalizador falla con los motivos ``traza_invalida`` /
    ``traza_multiple`` aunque la causa real sea la compresión, así
    que para esos dos motivos se informa de la **calidad de imagen
    insuficiente** como causa posible —junto con la traza no
    esperada—, sin afirmar nada que no se sepa (no hay
    diagnósticos en el mensaje).
    """
    base = f"No se pudo digitalizar la imagen (motivo: {exc.motivo})."
    if exc.motivo in ("traza_invalida", "traza_multiple"):
        return (
            f"{base} No se pudo digitalizar una única traza continua: "
            "suele deberse a una calidad de imagen insuficiente "
            "(compresión JPEG fuerte, foto borrosa o de baja resolución) "
            "o a que la imagen no tenga una sola traza sobre la "
            "cuadrícula estándar. Sube una imagen más nítida (PNG o "
            f"JPEG de alta calidad). Detalle: {exc.mensaje}"
        )
    return f"{base} {exc.mensaje}"


def _detalle_validacion_senal(exc: ValidationError, n_muestras: int) -> list | str:
    """Traduce la validación Pydantic de la señal a un 422 legible.

    Si la señal digitalizada es más corta que
    :data:`~app.schemas.MIN_SIGNAL_SAMPLES` (defecto **D-3** de QA:
    confirmar que ese mínimo también se aplica al endpoint de
    imagen) se responde con un mensaje explícito en español; el
    resto de errores de validación se devuelven tal cual los
    produce Pydantic (mismo contrato que JSON/CSV).
    """
    errores = exc.errors()
    if any(
        error.get("loc") == ("signal",) and error.get("type") == "too_short"
        for error in errores
    ):
        return (
            f"La imagen digitalizada produce solo {n_muestras} muestras; "
            f"se requieren al menos {MIN_SIGNAL_SAMPLES} (imagen demasiado "
            "corta). Sube una tira ECG más larga."
        )
    return jsonable_encoder(errores)


@router.post("/ecg/analyze", response_model=AnalysisResponse)
def analyze_ecg(
    payload: AnalyzeRequest,
    repository: EcgRepository = Depends(get_repository),
) -> AnalysisResponse:
    """Analiza una señal ECG enviada como JSON.

    Ejemplo de petición:

    ```json
    {"signal": [0.1, 0.2, ...], "sample_rate_hz": 500, "units": "mV"}
    ```
    """
    stored = run_analysis(
        signal=payload.signal,
        sample_rate_hz=payload.sample_rate_hz,
        units=payload.units,
        filename=payload.filename,
        repository=repository,
    )
    return AnalysisResponse(**analyze_result(stored))


@router.post("/ecg/analyze/file", response_model=AnalysisResponse)
async def analyze_ecg_file(
    file: UploadFile = File(
        description="CSV con una columna de valores (cabecera opcional)."
    ),
    sample_rate_hz: int = Form(
        ge=MIN_SAMPLE_RATE_HZ, le=MAX_SAMPLE_RATE_HZ
    ),
    units: Literal["mV", "uV"] = Form(default="mV"),
    repository: EcgRepository = Depends(get_repository),
) -> AnalysisResponse:
    """Analiza un ECG subido como archivo CSV (multipart).

    El CSV debe tener **una columna** de valores numéricos;
    se acepta una fila de cabecera (se ignora). La
    validación es la misma que ``POST /ecg/analyze``.
    """
    content = await file.read()
    if len(content) > MAX_CSV_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"El archivo supera {MAX_CSV_BYTES} bytes.",
        )
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=422,
            detail="El archivo debe ser UTF-8.",
        ) from exc

    values = parse_csv_values(text)
    try:
        payload = AnalyzeRequest(
            signal=values,
            sample_rate_hz=sample_rate_hz,
            units=units,
            filename=file.filename,
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=jsonable_encoder(exc.errors()),
        ) from exc

    stored = run_analysis(
        signal=payload.signal,
        sample_rate_hz=payload.sample_rate_hz,
        units=payload.units,
        filename=payload.filename,
        repository=repository,
    )
    return AnalysisResponse(**analyze_result(stored))


@router.post("/ecg/analyze/image", response_model=ImageAnalysisResponse)
async def analyze_ecg_image(
    file: UploadFile = File(
        description=(
            "Imagen de ECG single-lead (PNG, JPEG o WEBP): "
            "foto o escaneo de una tira sobre papel estándar."
        )
    ),
    sample_rate_hz: int | None = Form(
        default=None,
        ge=MIN_SAMPLE_RATE_HZ,
        le=MAX_SAMPLE_RATE_HZ,
        description=(
            "Frecuencia de muestreo de salida (1-5000 Hz), opcional. "
            "Por defecto (omitido) se INFERE de la cuadrícula del "
            "papel: px_per_mm x 25 Hz (p. ej. 10 px/mm → 250 Hz); si "
            "se envía, la señal digitalizada se resamplea a ese fs."
        ),
    ),
    units: Literal["mV"] = Form(
        default="mV",
        description=(
            "Unidades de la señal. Fijo en mV: el digitalizador "
            "calibra con 10 mm/mV, así que la señal SIEMPRE sale en "
            "mV; cualquier otro valor (p. ej. uV) → 422."
        ),
    ),
    repository: EcgRepository = Depends(get_repository),
) -> ImageAnalysisResponse:
    """Analiza una imagen de ECG (foto o escaneo) subida como multipart.

    Flujo: decodifica la imagen → la digitaliza con
    :func:`app.ecg_image.digitize_image` (papel estándar 25 mm/s,
    10 mm/mV, cuadrícula 1 mm) → construye un ``AnalyzeRequest`` y
    reutiliza el **mismo pipeline** que ``POST /ecg/analyze``
    (filtrado → features → modelo → persistencia). Los campos de
    resultado son los mismos que JSON/CSV, incluido
    ``model_version`` (real si hay artefacto, heurístico si no).

    **Contrato de respuesta** (T17c-0, issue #89): se responde con
    :class:`~app.schemas.ImageAnalysisResponse`, que **extiende**
    :class:`~app.schemas.AnalysisResponse` con dos campos propios:

    - ``signal``: la **traza digitalizada en mV** — exactamente la
      señal que entró en el pipeline (AC #6 de #79: el frontend la
      muestra para que el usuario la confirme);
    - ``sample_rate_hz``: la frecuencia efectiva de esa traza (la
      inferida de la cuadrícula o la inyectada en el Form).

    Se eligió un modelo **propio de este endpoint** —y no campos
    opcionales en ``AnalysisResponse``— para **no alterar** el
    contrato/OpenAPI de ``POST /ecg/analyze`` y
    ``POST /ecg/analyze/file``. ``GET /ecg/{id}`` sigue
    devolviendo ``AnalysisResponse`` sin traza: el MVP no persiste
    las muestras en la DB, así que no puede incluirlas sin un
    cambio de esquema fuera del alcance de #89.

    Campos de formulario:

    - ``file``: imagen en ``image/png``, ``image/jpeg`` o
      ``image/webp`` con extensión coherente (``.png``, ``.jpg``,
      ``.jpeg``, ``.webp``). Otro content-type o extensión → 422;
      más de 25 MB → 413.
    - ``sample_rate_hz``: **opcional**. Por defecto la frecuencia se
      **infiere de la cuadrícula** (``px_per_mm x 25``; ver
      :func:`app.ecg_image.digitize_image`). Si se envía, la señal
      se resamplea a ese ``fs`` antes del pipeline (p. ej. para
      forzar el ``fs`` que espera el modelo).
    - ``units``: **fijo en ``mV``** (único valor admitido). El
      digitalizador calibra 10 mm/mV, de modo que la señal siempre
      se entrega en mV y no hay conversión que aplicar; enviar
      ``uV`` responde 422.

    Errores (nunca 500):

    - **413**: archivo mayor que 25 MB.
    - **422**: formato no admitido; imagen corrupta o no
      decodificable; o fallo de digitalización
      (:class:`~app.ecg_image.ImageDigitizationError`) con
      ``detail`` en español que incluye el ``motivo``
      (``imagen_ilegible``, ``sin_cuadrícula``, ``traza_multiple``,
      ``traza_invalida``). Para los motivos de traza el mensaje es
      honesto sobre la posible causa de **calidad de imagen
      insuficiente** (defecto D-1 de QA: un JPEG muy comprimido
      falla con esos motivos), sin inventar diagnósticos.
    - **422**: señal digitalizada con menos de
      :data:`~app.schemas.MIN_SIGNAL_SAMPLES` (100) muestras o con
      valores no finitos (misma validación Pydantic que JSON/CSV,
      defecto D-3 de QA).

    El registro se persiste con ``filename`` = nombre del archivo
    subido. Todo el procesamiento es local: sin red y sin datos de
    pacientes (los tests usan imágenes sintéticas).
    """
    content = await file.read()
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"El archivo supera {MAX_IMAGE_BYTES} bytes (25 MB).",
        )

    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type not in IMAGE_CONTENT_TYPES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Formato no soportado: {content_type or 'desconocido'}. "
                "Formatos aceptados: image/png, image/jpeg, image/webp."
            ),
        )
    suffix = Path(file.filename or "").suffix.lower()
    if suffix and suffix not in IMAGE_SUFFIXES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Extensión no soportada: {suffix}. "
                "Formatos aceptados: .png, .jpg, .jpeg, .webp."
            ),
        )

    try:
        digitized = digitize_image(content, sample_rate_hz=sample_rate_hz)
    except ImageDigitizationError as exc:
        raise HTTPException(
            status_code=422,
            detail=_detalle_digitalizacion(exc),
        ) from exc
    except Exception as exc:  # una imagen rota nunca debe responder 500 (AC #79-3)
        logger.warning(
            "Digitalización de imagen falló de forma inesperada (%s: %s)",
            type(exc).__name__,
            exc,
        )
        raise HTTPException(
            status_code=422,
            detail="No se pudo procesar la imagen: archivo corrupto o no soportado.",
        ) from exc

    filename = (file.filename or "").strip()[:255] or None
    try:
        payload = AnalyzeRequest(
            signal=digitized.signal,
            sample_rate_hz=digitized.sample_rate_hz,
            units=units,
            filename=filename,
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=_detalle_validacion_senal(exc, len(digitized.signal)),
        ) from exc

    stored = run_analysis(
        signal=payload.signal,
        sample_rate_hz=payload.sample_rate_hz,
        units=payload.units,
        filename=payload.filename,
        repository=repository,
    )
    # T17c-0: además del resultado, la traza digitalizada y su fs
    # (lo que el modelo realmente analizó; en mV, unidades fijas).
    return ImageAnalysisResponse(
        **analyze_result(stored),
        signal=payload.signal,
        sample_rate_hz=payload.sample_rate_hz,
    )


@router.get("/ecg/{record_id}", response_model=AnalysisResponse)
def get_ecg(
    record_id: str,
    repository: EcgRepository = Depends(get_repository),
) -> AnalysisResponse:
    """Devuelve un análisis almacenado.

    ``record_id`` puede ser el **id del análisis** (el campo
    ``id`` de la respuesta) o el **id del registro ECG**
    (``ecg_record_id``; en ese caso devuelve el análisis
    más reciente de ese registro). 404 si no existe.

    **Sin traza** (decisión T17c-0, #89): responde
    ``AnalysisResponse`` (mismo contrato que JSON/CSV) **sin**
    ``signal``/``sample_rate_hz``. El MVP no persiste las muestras
    en la DB (``ecg_records`` guarda solo ``signal_metadata``), así
    que exponerlas exigiría un cambio de esquema fuera del alcance
    de #89; la traza digitalizada viaja en la respuesta de
    ``POST /ecg/analyze/image``.
    """
    try:
        uid = uuid.UUID(record_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail="Análisis no encontrado.",
        ) from exc

    stored = repository.get_analysis(uid)
    if stored is None:
        stored = repository.get_latest_analysis_for_record(uid)
    if stored is None:
        raise HTTPException(
            status_code=404,
            detail="Análisis no encontrado.",
        )
    return AnalysisResponse(**analyze_result(stored))
