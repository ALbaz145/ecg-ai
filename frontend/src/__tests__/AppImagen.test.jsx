import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App.jsx';
import {
  imagenSintetica,
  respuestaImagen,
  respuestaJson,
} from '../test/fixtures.js';

/** Selecciona la imagen en el formulario (sin analizar aún). */
async function subirImagen(user, archivo = imagenSintetica()) {
  await user.click(screen.getByRole('radio', { name: 'Subir imagen ECG' }));
  // userEvent.setup({ applyAccept: false }) en estos tests: no se
  // filtran archivos por el `accept` (queremos probar la validación).
  await user.upload(screen.getByLabelText('Imagen de ECG'), archivo);
}

describe('App — flujo de imagen (T17c)', () => {
  let fetchMock;

  beforeEach(() => {
    fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.clearAllMocks();
  });

  it('flujo completo: imagen → preview → analizar → traza digitalizada y confianza', async () => {
    fetchMock.mockImplementation(async () => respuestaJson(respuestaImagen()));
    const user = userEvent.setup({ applyAccept: false });
    render(<App />);

    // Aviso educativo visible desde el inicio (AC global #5)
    expect(
      screen.getByText('Herramienta educativa, no es diagnóstico médico'),
    ).toBeInTheDocument();

    await subirImagen(user);

    // Vista previa accesible antes de analizar
    expect(
      await screen.findByAltText(
        'Vista previa de la imagen seleccionada: ecg.png',
      ),
    ).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Analizar' }));

    // Llamada correcta al endpoint (multipart, sin sample_rate_hz:
    // el backend lo infiere de la cuadrícula)
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, opciones] = fetchMock.mock.calls[0];
    expect(url).toBe('http://localhost:8000/ecg/analyze/image');
    expect(opciones.method).toBe('POST');
    expect(opciones.body).toBeInstanceOf(FormData);
    expect(opciones.body.get('file')).toBeInstanceOf(File);
    expect(opciones.body.get('file').name).toBe('ecg.png');
    expect(opciones.body.has('sample_rate_hz')).toBe(false);

    // Resultado anunciado en la región viva + panel de resultado
    const resumen = await screen.findByRole('status');
    expect(resumen).toHaveAttribute('aria-live', 'polite');
    expect(resumen).toHaveTextContent('Taquicardia');
    expect(resumen).toHaveTextContent('87');
    expect(screen.getByRole('progressbar')).toHaveAttribute(
      'aria-valuenow',
      '87',
    );

    // TRAZA DIGITALIZADA visible: la gráfica pinta `signal` y
    // `sample_rate_hz` de ImageAnalysisResponse (AC #6)
    expect(
      screen.getByRole('img', { name: /300 muestras a 250 Hz/ }),
    ).toBeInTheDocument();

    // Zonas anómalas también como texto (no solo color)
    expect(screen.getByText('Zonas anómalas (1)')).toBeInTheDocument();

    // El archivo queda registrado en el historial de la sesión
    expect(
      screen.getByRole('heading', { name: /Historial de análisis/ }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: /archivo ecg\.png/ }),
    ).toBeInTheDocument();

    // Aviso educativo intacto con el resultado
    expect(
      screen.getByText('Herramienta educativa, no es diagnóstico médico'),
    ).toBeInTheDocument();
  });

  it('anuncia el 422 del backend (detail en español) en la región viva', async () => {
    fetchMock.mockImplementation(async () =>
      respuestaJson(
        { detail: 'La imagen no se puede digitalizar: traza ilegible.' },
        422,
      ),
    );
    const user = userEvent.setup({ applyAccept: false });
    render(<App />);

    await subirImagen(user);
    await user.click(screen.getByRole('button', { name: 'Analizar' }));

    const region = await screen.findByTestId('region-viva');
    expect(region).toHaveAttribute('aria-live', 'polite');
    expect(region).toHaveTextContent('422');
    expect(region).toHaveTextContent('traza ilegible');
    // No se muestra resultado parcial
    expect(screen.queryByRole('status')).not.toBeInTheDocument();
  });

  it('rechazo en cliente (tipo no permitido): no se llama a fetch', async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<App />);

    await subirImagen(
      user,
      new File(['datos'], 'ecg.txt', { type: 'text/plain' }),
    );
    await user.click(screen.getByRole('button', { name: 'Analizar' }));

    const resumen = await screen.findByRole('alert');
    expect(resumen).toHaveTextContent('Formato de imagen no permitido');
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('rechazo en cliente (>25 MB): no se llama a fetch', async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<App />);

    const grande = imagenSintetica('grande.png');
    Object.defineProperty(grande, 'size', { value: 25_000_001 });
    await subirImagen(user, grande);
    await user.click(screen.getByRole('button', { name: 'Analizar' }));

    const resumen = await screen.findByRole('alert');
    expect(resumen).toHaveTextContent('25 MB');
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('rechazo en cliente (archivo vacío): no se llama a fetch', async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<App />);

    await subirImagen(
      user,
      new File([], 'vacio.png', { type: 'image/png' }),
    );
    await user.click(screen.getByRole('button', { name: 'Analizar' }));

    const resumen = await screen.findByRole('alert');
    expect(resumen).toHaveTextContent('vacío');
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
