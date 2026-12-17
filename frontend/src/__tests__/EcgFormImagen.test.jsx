import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import EcgForm, { MAX_BYTES_IMAGEN } from '../components/EcgForm.jsx';
import { imagenSintetica } from '../test/fixtures.js';

async function seleccionarImagen(user, archivo) {
  await user.click(screen.getByRole('radio', { name: 'Subir imagen ECG' }));
  // El user de estos tests usa { applyAccept: false } en setup() para
  // que user-event no descarte archivos fuera del `accept` (queremos
  // probar la validación del cliente).
  await user.upload(screen.getByLabelText('Imagen de ECG'), archivo);
}

describe('EcgForm — modo imagen', () => {
  let onAnalizar;

  beforeEach(() => {
    onAnalizar = vi.fn();
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  it('ofrece el tercer modo con accept de imagen y documenta la inferencia de fs', async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<EcgForm onAnalizar={onAnalizar} />);

    await user.click(screen.getByRole('radio', { name: 'Subir imagen ECG' }));

    const input = screen.getByLabelText('Imagen de ECG');
    expect(input).toHaveAttribute('type', 'file');
    expect(input).toHaveAttribute('accept', 'image/png,image/jpeg,image/webp');
    // Sin input de frecuencia: el backend la infiere de la cuadrícula
    expect(
      screen.queryByLabelText('Frecuencia de muestreo (Hz)'),
    ).not.toBeInTheDocument();
    expect(
      screen.getByText(/la infiere de la cuadrícula de la imagen/),
    ).toBeInTheDocument();
    // Sin selector de unidades: el contrato fija mV
    expect(
      screen.queryByRole('radio', { name: 'mV (milivoltios)' }),
    ).not.toBeInTheDocument();
  });

  it('muestra el nombre del archivo y la vista previa accesible (alt descriptivo)', async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<EcgForm onAnalizar={onAnalizar} />);

    await seleccionarImagen(user, imagenSintetica());

    expect(
      screen.getByText('Archivo seleccionado: ecg.png'),
    ).toBeInTheDocument();
    const preview = await screen.findByAltText(
      'Vista previa de la imagen seleccionada: ecg.png',
    );
    expect(preview.tagName).toBe('IMG');
    expect(preview.getAttribute('src')).toBeTruthy();
  });

  it('envía modo imagen con el archivo, filename y unidades mV (sin señal)', async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<EcgForm onAnalizar={onAnalizar} />);

    await seleccionarImagen(user, imagenSintetica('traza.webp', 'image/webp'));
    await user.click(screen.getByRole('button', { name: 'Analizar' }));

    expect(onAnalizar).toHaveBeenCalledTimes(1);
    const payload = onAnalizar.mock.calls[0][0];
    expect(payload.modo).toBe('imagen');
    expect(payload.archivo.name).toBe('traza.webp');
    expect(payload.filename).toBe('traza.webp');
    expect(payload.unidades).toBe('mV');
    expect(payload.sampleRateHz).toBeNull();
    expect(payload.signal).toBeUndefined();
  });

  it('rechaza un tipo de archivo no permitido (sin llegar a la API)', async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<EcgForm onAnalizar={onAnalizar} />);

    await seleccionarImagen(
      user,
      new File(['%PDF-1.4'], 'informe.pdf', { type: 'application/pdf' }),
    );
    await user.click(screen.getByRole('button', { name: 'Analizar' }));

    const resumen = await screen.findByRole('alert');
    expect(resumen).toHaveTextContent('Formato de imagen no permitido');
    expect(resumen).toHaveTextContent('PNG, JPEG o WebP');
    expect(onAnalizar).not.toHaveBeenCalled();
  });

  it('rechaza una imagen de más de 25 MB (413 en cliente)', async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<EcgForm onAnalizar={onAnalizar} />);

    const grande = imagenSintetica('grande.png');
    Object.defineProperty(grande, 'size', {
      value: MAX_BYTES_IMAGEN + 1,
    });
    await seleccionarImagen(user, grande);
    await user.click(screen.getByRole('button', { name: 'Analizar' }));

    const resumen = await screen.findByRole('alert');
    expect(resumen).toHaveTextContent('25 MB');
    expect(onAnalizar).not.toHaveBeenCalled();
  });

  it('rechaza una imagen vacía', async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<EcgForm onAnalizar={onAnalizar} />);

    await seleccionarImagen(
      user,
      new File([], 'vacio.png', { type: 'image/png' }),
    );
    await user.click(screen.getByRole('button', { name: 'Analizar' }));

    const resumen = await screen.findByRole('alert');
    expect(resumen).toHaveTextContent('vacío');
    expect(onAnalizar).not.toHaveBeenCalled();
  });

  it('rechaza analizar sin seleccionar imagen', async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<EcgForm onAnalizar={onAnalizar} />);

    await user.click(screen.getByRole('radio', { name: 'Subir imagen ECG' }));
    await user.click(screen.getByRole('button', { name: 'Analizar' }));

    const resumen = await screen.findByRole('alert');
    expect(resumen).toHaveTextContent('Selecciona una imagen de ECG');
    expect(onAnalizar).not.toHaveBeenCalled();
  });

  it('los errores de imagen se asocian al campo (aria-describedby + aria-invalid)', async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<EcgForm onAnalizar={onAnalizar} />);

    await seleccionarImagen(
      user,
      new File(['x'], 'nota.txt', { type: 'text/plain' }),
    );
    await user.click(screen.getByRole('button', { name: 'Analizar' }));

    await screen.findByRole('alert');
    const input = screen.getByLabelText('Imagen de ECG');
    expect(input).toHaveAttribute('aria-invalid', 'true');
    expect(input).toHaveAttribute('aria-describedby', 'archivo-hint archivo-error');
    expect(document.getElementById('archivo-error')).toHaveTextContent(
      'Formato de imagen no permitido',
    );
  });

  it('cambiar de modo limpia los errores del modo anterior (D-1)', async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<EcgForm onAnalizar={onAnalizar} />);

    // Modo texto con la frecuencia vacía → error de ese campo
    await user.clear(screen.getByLabelText('Frecuencia de muestreo (Hz)'));
    await user.click(screen.getByRole('button', { name: 'Analizar' }));
    const resumen = await screen.findByRole('alert');
    expect(resumen).toHaveTextContent('Introduce la frecuencia de muestreo');

    // Al pasar a modo imagen ese campo ya no existe: el alert debe
    // desaparecer en vez de seguir anunciando un error imposible de corregir
    await user.click(screen.getByRole('radio', { name: 'Subir imagen ECG' }));
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(
      screen.queryByText('Introduce la frecuencia de muestreo'),
    ).not.toBeInTheDocument();

    // Y el formulario de imagen arranca sin errores residuales
    await user.click(screen.getByRole('button', { name: 'Analizar' }));
    const nuevoResumen = await screen.findByRole('alert');
    expect(nuevoResumen).toHaveTextContent('Selecciona una imagen de ECG');
    expect(nuevoResumen).not.toHaveTextContent('frecuencia de muestreo');
  });
});
