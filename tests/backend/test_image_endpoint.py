"""Pruebas de ``POST /ecg/analyze/image`` (multipart, T17b, issue #81).

Todas las imágenes son **sintéticas**: se renderizan con
``tests/backend/render.py`` sobre papel ECG estándar (25 mm/s,
10 mm/mV) en ``tmp_path``. Sin red, sin ``data/`` y sin datos de
pacientes (AC de #79).

Cobertura frente a los AC de #81 y #89 (T17c-0):

- camino feliz: imagen válida → 200, contrato
  ``ImageAnalysisResponse`` (= ``AnalysisResponse`` + ``signal``
  y ``sample_rate_hz``, T17c-0), persistente y consultable vía
  ``GET /ecg/{id}`` (que sigue **sin** traza: el MVP no persiste
  muestras), con ``filename`` = nombre subido;
- **traza digitalizada + fs** (AC #89-1): longitud ≥ 100, valores
  finitos en rango mV coherente, fs = el inferido de la cuadrícula
  o el inyectado en el Form, y correlación ≥ 0,90 con la señal
  original;
- contratos JSON/CSV intactos (AC #89-2, tests existentes sin
  cambios + aserción OpenAPI);
- ``model_version`` coherente: heurístico sin artefacto (aislamiento
  de ``conftest``) y **real** con artefacto entrenado;
- ``sample_rate_hz``: por defecto se **infiere de la cuadrícula**
  (10 px/mm → 250 Hz) y el Form opcional lo sobreescribe;
- matriz de errores 413/422: >25 MB, content-type/extensión no
  admitidos, archivo no imagen, imagen corrupta, JPEG de baja
  calidad (D-1), sin cuadrícula, doble traza y señal digitalizada
  < 100 muestras (D-3, vía ``MIN_SIGNAL_SAMPLES``).
"""

from __future__ import annotations

import io
import math
import uuid
from pathlib import Path

import numpy as np
import pytest
from app.baseline import save_model, train_from_dataset
from app.ecg_image import digitize_image, fidelity_correlation
from app.mitbih_dataset import EcgDataset
from app.model import MODEL_VERSION as HEURISTIC_VERSION
from app.model_loader import MODEL_PATH_ENV
from app.schemas import MIN_SIGNAL_SAMPLES
from PIL import Image, ImageDraw

from tests.backend.render import BACKGROUND, render_ecg_image
from tests.backend.synthetic import synthetic_ecg
from tests.backend.test_inference import _dataset_sintetico

CONTRACT_KEYS = {
    "id",
    "ecg_record_id",
    "anomalia",
    "confianza",
    "zonas_anomalas",
    "model_version",
}

#: Contrato de ``POST /ecg/analyze/image`` (T17c-0, #89): el de
#: JSON/CSV **más** la traza digitalizada y su frecuencia.
IMAGE_CONTRACT_KEYS = CONTRACT_KEYS | {"signal", "sample_rate_hz"}

#: Tamaño máximo de imagen aceptado (debe coincidir con el router).
MAX_IMAGE_BYTES = 25_000_000

#: Frecuencia de muestreo del artefacto real (fs de MIT-BIH, T09).
FS_MODELO = 360.0


@pytest.fixture(scope="module")
def artefacto_imagen(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Artefacto real entrenado con datos sintéticos aprendibles (patrón T14, #17).

    Se entrena una sola vez por módulo (mismo dataset fijo que
    ``test_e2e_modelo_real.py``) para verificar que el endpoint de
    imagen responde con ``model_version`` real cuando hay artefacto.
    """
    X, y, paciente_id = _dataset_sintetico()
    dataset = EcgDataset(
        X=X,
        y=y,
        paciente_id=paciente_id,
        records=tuple(sorted(set(paciente_id.tolist()))),
        lead=0,
        fs=FS_MODELO,
        dataset_id="t17b-e2e-imagen",
    )
    model, metrics = train_from_dataset(dataset)
    assert metrics.accuracy > 0.5  # dataset aprendible (5 clases AAMI)
    return save_model(model, tmp_path_factory.mktemp("t17b") / "baseline.joblib")


@pytest.fixture
def client_modelo_real(
    client, artefacto_imagen: Path, monkeypatch: pytest.MonkeyPatch
):
    """Cliente con ``MODEL_PATH`` apuntando al artefacto real de ``tmp_path``."""
    monkeypatch.setenv(MODEL_PATH_ENV, str(artefacto_imagen))
    return client


def _senal(fs: int = 250, duration_s: float = 5.0, bpm: float = 70.0) -> list[float]:
    """Señal ECG-like limpia (sin ruido ni deriva) a ``fs`` conocido."""
    return synthetic_ecg(
        sample_rate_hz=fs,
        duration_s=duration_s,
        bpm=bpm,
        noise_sigma_mv=0.0,
        baseline_wander_mv=0.0,
    )


def _png_bytes(
    tmp_path: Path,
    signal: list[float],
    fs: int = 250,
    *,
    px_per_mm: int = 10,
    name: str = "tira.png",
) -> bytes:
    """Renderiza ``signal`` a PNG sobre papel estándar y devuelve los bytes."""
    path = render_ecg_image(signal, fs, tmp_path / name, px_per_mm=px_per_mm)
    return path.read_bytes()


def _jpeg_bytes(png: bytes, quality: int) -> bytes:
    """Recodifica un PNG a JPEG con ``quality`` (simula compresión de foto)."""
    buffer = io.BytesIO()
    with Image.open(io.BytesIO(png)) as img:
        img.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _post_image(
    client,
    data: bytes,
    *,
    filename: str = "tira.png",
    content_type: str = "image/png",
    **form: str,
):
    return client.post(
        "/ecg/analyze/image",
        files={"file": (filename, data, content_type)},
        data=form,
    )


# ---------------------------------------------------------------------------
# Camino feliz: 200, contrato, persistencia y fs
# ---------------------------------------------------------------------------


def test_imagen_png_valida_200(client, tmp_path: Path) -> None:
    """AC #81-1/#89-1: imagen sintética válida → 200 con contrato de imagen."""
    data = _png_bytes(tmp_path, _senal())
    response = _post_image(client, data)

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == IMAGE_CONTRACT_KEYS
    assert body["anomalia"] == "normal"
    assert 0.0 <= body["confianza"] <= 1.0
    # Sin artefacto (aislamiento de conftest) → heurístico intacto.
    assert body["model_version"] == HEURISTIC_VERSION == "heuristic-mvp-0.1.0"
    uuid.UUID(body["id"])
    uuid.UUID(body["ecg_record_id"])


def test_imagen_valida_persistente_y_consultable(
    client, fake_repository, tmp_path: Path
) -> None:
    """AC #81-1: el resultado queda guardado y se lee con GET /ecg/{id}.

    El GET devuelve el **subconjunto compartido** (sin ``signal``/
    ``sample_rate_hz``): el MVP no persiste las muestras en la DB,
    así que no puede exponer la traza (decisión T17c-0, #89; ver el
    docstring de ``get_ecg``).
    """
    data = _png_bytes(tmp_path, _senal(), name="tira_ecg.png")
    response = _post_image(client, data, filename="tira_ecg.png")
    assert response.status_code == 200
    body = response.json()

    obtenido = client.get(f"/ecg/{body['id']}")
    assert obtenido.status_code == 200
    assert set(obtenido.json().keys()) == CONTRACT_KEYS
    assert obtenido.json() == {clave: body[clave] for clave in CONTRACT_KEYS}

    # El registro usa el nombre del archivo subido (AC #81).
    registro = fake_repository.records[uuid.UUID(body["ecg_record_id"])]
    assert registro["filename"] == "tira_ecg.png"


def test_respuesta_incluye_traza_digitalizada_y_fs(
    client, tmp_path: Path
) -> None:
    """AC #89-1: la respuesta de imagen trae la traza + ``sample_rate_hz``.

    La traza es **la que analizó el pipeline**: longitud ≥ 100,
    valores finitos en rango mV coherente con papel calibrado a
    10 mm/mV, correlación ≥ 0,90 con la señal original (umbral de
    fidelidad de T17a) y ``sample_rate_hz`` = el inferido de la
    cuadrícula (10 px/mm → 250 Hz).
    """
    original = _senal(fs=250, duration_s=5.0)
    data = _png_bytes(tmp_path, original, fs=250, px_per_mm=10)
    response = _post_image(client, data)

    assert response.status_code == 200
    body = response.json()
    traza = body["signal"]

    assert len(traza) >= MIN_SIGNAL_SAMPLES
    assert all(math.isfinite(v) for v in traza)
    # Rango mV coherente: sin picos de digitalización descabellados.
    assert max(abs(v) for v in traza) <= 10.0
    # fs = el inferido de la cuadrícula.
    assert body["sample_rate_hz"] == 250
    # Es realmente la traza de la imagen (no un relleno inventado).
    assert fidelity_correlation(original, traza) >= 0.90


def test_traza_devuelve_el_sample_rate_inyectado(
    client, tmp_path: Path
) -> None:
    """AC #89-1: con ``sample_rate_hz`` en el Form, la traza va a ese fs."""
    original = _senal(fs=250, duration_s=4.0)
    data = _png_bytes(tmp_path, original, fs=250, px_per_mm=10)
    response = _post_image(client, data, sample_rate_hz="125")

    assert response.status_code == 200
    body = response.json()
    assert body["sample_rate_hz"] == 125
    # Resampleada: ~4 s a 125 Hz ≈ 500 muestras (margen generoso).
    assert 400 <= len(body["signal"]) <= 600
    assert all(math.isfinite(v) for v in body["signal"])


def test_fs_inferido_de_la_cuadricula_por_defecto(client, fake_repository, tmp_path: Path) -> None:
    """Sin ``sample_rate_hz`` el fs sale de la cuadrícula: 10 px/mm → 250 Hz."""
    data = _png_bytes(tmp_path, _senal(), px_per_mm=10)
    response = _post_image(client, data)
    assert response.status_code == 200
    body = response.json()
    registro = fake_repository.records[uuid.UUID(body["ecg_record_id"])]
    assert registro["signal_metadata"]["sample_rate_hz"] == 250
    assert registro["signal_metadata"]["units"] == "mV"


def test_sample_rate_form_sobreescribe_al_inferido(client, fake_repository, tmp_path: Path) -> None:
    """Form opcional: ``sample_rate_hz`` explícito → resample antes del pipeline."""
    data = _png_bytes(tmp_path, _senal(), px_per_mm=10)
    response = _post_image(client, data, sample_rate_hz="125")
    assert response.status_code == 200
    body = response.json()
    registro = fake_repository.records[uuid.UUID(body["ecg_record_id"])]
    assert registro["signal_metadata"]["sample_rate_hz"] == 125


def test_units_mV_explicito_aceptado(client, tmp_path: Path) -> None:
    """El Form ``units`` admite su único valor documentado: ``mV``."""
    data = _png_bytes(tmp_path, _senal())
    response = _post_image(client, data, units="mV")
    assert response.status_code == 200
    assert response.json()["model_version"]


def test_units_uV_rechazado_422(client, tmp_path: Path) -> None:
    """La señal digitalizada SIEMPRE está en mV: ``uV`` → 422, no conversión silenciosa."""
    data = _png_bytes(tmp_path, _senal())
    response = _post_image(client, data, units="uV")
    assert response.status_code == 422
    assert "mV" in str(response.json()["detail"])


@pytest.mark.parametrize(
    ("filename", "content_type", "quality"),
    [
        ("tira.jpg", "image/jpeg", 92),
        ("tira.webp", "image/webp", 90),
    ],
)
def test_jpeg_y_webp_validos_200(
    client, tmp_path: Path, filename: str, content_type: str, quality: int
) -> None:
    """AC #81-2: también se aceptan JPEG y WEBP (no solo PNG)."""
    png = _png_bytes(tmp_path, _senal())
    if content_type == "image/jpeg":
        data = _jpeg_bytes(png, quality)
    else:
        buffer = io.BytesIO()
        with Image.open(io.BytesIO(png)) as img:
            img.convert("RGB").save(buffer, format="WEBP", quality=quality)
        data = buffer.getvalue()

    response = _post_image(client, data, filename=filename, content_type=content_type)
    assert response.status_code == 200
    assert response.json()["model_version"]


def test_imagen_con_modelo_real(client_modelo_real, tmp_path: Path) -> None:
    """AC #81-1: con artefacto, ``model_version`` es el real (mismo pipeline)."""
    data = _png_bytes(tmp_path, _senal())
    response = _post_image(client_modelo_real, data)

    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "baseline-sklearn-0.2.0"
    assert 0.0 <= body["confianza"] <= 1.0


# ---------------------------------------------------------------------------
# Matriz de errores: 413 y 422 (nunca 500)
# ---------------------------------------------------------------------------


def test_archivo_demasiado_grande_413(client) -> None:
    """AC #81-2: > 25 MB → 413 (mismo límite que el CSV)."""
    grande = b"\x00" * (MAX_IMAGE_BYTES + 1)
    response = _post_image(client, grande, filename="enorme.png")
    assert response.status_code == 413
    assert "25 MB" in str(response.json()["detail"])


def test_content_type_no_soportado_422(client) -> None:
    """AC #81-2: que no sea imagen (content-type) → 422 con detalle claro."""
    response = _post_image(
        client, b"a,b,c\n1,2,3\n", filename="datos.csv", content_type="text/csv"
    )
    assert response.status_code == 422
    detail = str(response.json()["detail"])
    assert "text/csv" in detail
    assert "image/png" in detail  # lista los formatos aceptados


def test_extension_no_soportada_422(client, tmp_path: Path) -> None:
    """Extensión incoherente con una imagen → 422 (content-type correcto)."""
    data = _png_bytes(tmp_path, _senal())
    response = _post_image(client, data, filename="tira.txt")
    assert response.status_code == 422
    assert ".txt" in str(response.json()["detail"])


def test_archivo_no_imagen_422(client) -> None:
    """Bytes que no son imagen (con content-type de imagen) → 422, nunca 500."""
    response = _post_image(client, b"esto no es una imagen", filename="tira.png")
    assert response.status_code == 422
    assert "decodificar" in str(response.json()["detail"]).lower()


def test_imagen_corrupta_truncada_422(client, tmp_path: Path) -> None:
    """PNG truncado (decodificación falla dentro de Pillow) → 422, nunca 500."""
    data = _png_bytes(tmp_path, _senal())
    response = _post_image(client, data[: len(data) // 2], filename="tira.png")
    assert response.status_code == 422
    assert "motivo: imagen_ilegible" in str(response.json()["detail"])


def test_jpeg_baja_calidad_q45_422(client, tmp_path: Path) -> None:
    """D-1 (QA): JPEG q45 → 422 con ``detail`` honesto y comprensible.

    El digitalizador responde ``traza_invalida`` aunque la causa sea
    la compresión; el endpoint lo traduce a un mensaje que habla de
    **calidad de imagen insuficiente** (sin inventar diagnósticos) y
    no se cae (sin 500).
    """
    png = _png_bytes(tmp_path, _senal())
    data = _jpeg_bytes(png, 45)

    response = _post_image(client, data, filename="foto.jpg", content_type="image/jpeg")

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, str) and detail
    assert "calidad" in detail.lower()
    assert "traza_invalida" in detail  # el motivo sigue expuesto
    assert "diagnos" not in detail.lower()  # no inventa diagnósticos


def test_imagen_sin_cuadricula_422(client, tmp_path: Path) -> None:
    """PNG válido sin cuadrícula estándar → 422 con el motivo del dominio."""
    blank = tmp_path / "blanco.png"
    Image.new("RGB", (600, 400), (255, 255, 255)).save(blank)

    response = _post_image(client, blank.read_bytes())
    assert response.status_code == 422
    assert "sin_cuadrícula" in str(response.json()["detail"])


def test_imagen_doble_traza_422(client, tmp_path: Path) -> None:
    """AC #79 (single-lead): dos trazas → 422 con el motivo, no un resultado."""
    data = _png_bytes(tmp_path, _senal(), name="doble-base.png")
    with Image.open(io.BytesIO(data)) as img:
        draw = ImageDraw.Draw(img)
        segunda = [(50 + i, 200 + 30 * np.sin(i / 15.0)) for i in range(1250)]
        draw.line(segunda, fill=(30, 60, 160), width=2)
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")

    response = _post_image(client, buffer.getvalue(), filename="doble.png")
    assert response.status_code == 422
    assert "traza_multiple" in str(response.json()["detail"])


def test_senal_corta_tras_digitalizar_422(client, tmp_path: Path) -> None:
    """D-3 (QA): < 100 muestras tras digitalizar → 422 vía MIN_SIGNAL_SAMPLES.

    Tira de 1,1 s a 3 px/mm: la digitalización **funciona** (82 muestras,
    75 Hz) pero por debajo del mínimo compartido por el contrato.
    """
    data = _png_bytes(
        tmp_path,
        _senal(duration_s=1.1),
        fs=250,
        px_per_mm=3,
        name="corta.png",
    )
    # Precondición del test: la digitalización sí termina (no es un 422 de dominio).
    assert len(digitize_image(data).signal) < MIN_SIGNAL_SAMPLES

    response = _post_image(client, data, filename="corta.png")
    assert response.status_code == 422
    detail = str(response.json()["detail"])
    assert str(MIN_SIGNAL_SAMPLES) in detail
    assert "muestras" in detail


def test_sin_archivo_422(client) -> None:
    """Sin campo ``file`` → 422 (validación de FastAPI)."""
    response = client.post("/ecg/analyze/image", data={"units": "mV"})
    assert response.status_code == 422


@pytest.mark.parametrize("valor", ["0", "9999"])
def test_sample_rate_fuera_de_rango_422(client, tmp_path: Path, valor: str) -> None:
    """``sample_rate_hz`` fuera de 1-5000 → 422 (misma validación que JSON/CSV)."""
    data = _png_bytes(tmp_path, _senal())
    response = _post_image(client, data, sample_rate_hz=valor)
    assert response.status_code == 422


def test_imagen_demasiada_pequena_422(client, tmp_path: Path) -> None:
    """Imagen válida pero diminuta → 422 ``imagen_ilegible``, nunca 500."""
    tiny = tmp_path / "pequena.png"
    Image.new("RGB", (20, 20), BACKGROUND).save(tiny)

    response = _post_image(client, tiny.read_bytes())
    assert response.status_code == 422
    assert "imagen_ilegible" in str(response.json()["detail"])


# ---------------------------------------------------------------------------
# Contrato documentado (docstring → OpenAPI)
# ---------------------------------------------------------------------------


def test_openapi_documenta_el_contrato(client) -> None:
    """AC #81-3: formatos, límites y errores quedan en OpenAPI (docstring)."""
    schema = client.get("/openapi.json").json()
    operacion = schema["paths"]["/ecg/analyze/image"]["post"]

    body_ref = operacion["requestBody"]["content"]["multipart/form-data"]["schema"][
        "$ref"
    ]
    body = schema["components"]["schemas"][body_ref.rsplit("/", 1)[-1]]
    assert set(body["properties"]) == {"file", "sample_rate_hz", "units"}
    assert body["required"] == ["file"]

    sample_rate = body["properties"]["sample_rate_hz"]
    # Opcional (nullable) con rango 1-5000: el límite vive en la rama entera.
    enteros = [rama for rama in sample_rate["anyOf"] if rama.get("type") == "integer"]
    assert enteros and enteros[0]["minimum"] == 1 and enteros[0]["maximum"] == 5000
    # El comportamiento por defecto (inferencia de la cuadrícula) está documentado.
    assert "infer" in sample_rate["description"].lower()

    units = body["properties"]["units"]
    assert units["const"] == "mV" and units["default"] == "mV"

    # El docstring documenta formatos, límites y errores.
    descripcion = operacion["description"]
    for texto in ("image/png", "image/webp", "25 MB", "413", "422", "MIN_SIGNAL_SAMPLES"):
        assert texto in descripcion


def _esquema_de_respuesta(schema: dict, path: str, metodo: str) -> dict:
    """Devuelve el esquema JSON del 200 de ``path[metodo]`` (resuelve ``$ref``)."""
    operacion = schema["paths"][path][metodo]
    referencia = operacion["responses"]["200"]["content"]["application/json"][
        "schema"
    ]["$ref"]
    return schema["components"]["schemas"][referencia.rsplit("/", 1)[-1]]


def test_openapi_respuesta_imagen_con_traza_y_json_csv_intactos(client) -> None:
    """AC #89-4: OpenAPI refleja el contrato propio de la imagen.

    La imagen responde ``ImageAnalysisResponse`` (``AnalysisResponse``
    + ``signal`` + ``sample_rate_hz``); ``/ecg/analyze``,
    ``/ecg/analyze/file`` y ``GET /ecg/{id}`` siguen con
    ``AnalysisResponse`` **sin** traza (AC #89-2).
    """
    schema = client.get("/openapi.json").json()

    imagen = _esquema_de_respuesta(schema, "/ecg/analyze/image", "post")
    assert imagen["title"] == "ImageAnalysisResponse"
    assert set(imagen["properties"]) == IMAGE_CONTRACT_KEYS
    assert set(imagen["required"]) == IMAGE_CONTRACT_KEYS
    # La traza documenta su mínimo y su rango de frecuencias.
    assert imagen["properties"]["signal"]["minItems"] == MIN_SIGNAL_SAMPLES
    frecuencia = imagen["properties"]["sample_rate_hz"]
    assert frecuencia["minimum"] == 1 and frecuencia["maximum"] == 5000

    for path, metodo in (
        ("/ecg/analyze", "post"),
        ("/ecg/analyze/file", "post"),
        ("/ecg/{record_id}", "get"),
    ):
        json_csv = _esquema_de_respuesta(schema, path, metodo)
        assert json_csv["title"] == "AnalysisResponse"
        assert set(json_csv["properties"]) == CONTRACT_KEYS
