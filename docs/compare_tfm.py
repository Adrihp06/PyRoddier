"""Desde la raíz: python -m docs.compare_tfm (pypdf y Pillow solo para el informe)."""

from pathlib import Path

import numpy as np
from astropy.io import fits
from matplotlib.colors import rgb_to_hsv
from matplotlib.figure import Figure
from pypdf import PdfReader
from scipy.ndimage import map_coordinates
from scipy.stats import spearmanr

from src.common.utils import calculate_center_of_mass, load_fits_image
from src.core.optical_preprocessing import preprocess_roddier
from src.core.roddier import reconstruct_modes


ROOT = Path(__file__).resolve().parents[1]
PAIRS = [('0027', '0012'), ('0033', '0017')]


def crop(image):
    y, x = calculate_center_of_mass(image)
    return image[y-125:y+125, x-125:x+125]


def reconstruct(pair, threshold):
    i, e = pair
    path = ROOT / f'images/Intrafocal-{i}R.fit'
    header = fits.getheader(path)
    pitch = header['XPIXSZ'] * header['XBINNING']
    intra = crop(load_fits_image(path))
    extra = crop(load_fits_image(ROOT / f'images/Extrafocal-{e}R.fit')[::-1, ::-1])
    signal, mask, center, radius, dz, intensity = preprocess_roddier(
        intra, extra, 1500, header['FOCALLEN'], pitch, threshold, return_intensity=True)
    k, basis = reconstruct_modes(signal, mask, 555, dz, pixel_size_um=pitch,
                                 intensity=intensity, center=center, radius=radius)
    wave = np.einsum('i,ijk->jk', k, basis)
    residual = k[4:] @ basis[4:, mask]
    print(f'{i}/{e} t={threshold}: d={dz:.3f} mm, RMS={wave[mask].std():.4f} λ, '
          f'PV={np.ptp(wave[mask]):.4f} λ, RMS Z5+={residual.std():.4f} λ')
    return wave, center, radius, mask


def similarity(rgb, wave, center, radius):
    # El PDF no aporta una LUT ni una escala. Ordenar por tono de magenta a rojo,
    # descartando grises, negros, transición rojo/magenta y los dos bordes.
    hue, sat, value = rgb_to_hsv(rgb / 255.).transpose(2, 0, 1)
    y, x = np.indices(hue.shape) - (len(hue)-1)/2
    rho = np.hypot(x, y)
    color = (sat > .5) & (value > .4) & (hue < .87)
    outer = np.percentile(rho[color], 99.5)
    x, y = x/outer, y/outer
    keep = color & (rho > .62*outer) & (rho < .94*outer)
    x, y = x[keep], y[keep]
    phase = map_coordinates(wave, [center[1]+radius*y, center[0]+radius*x], order=1)
    proxy = -hue[keep]
    plane = np.column_stack((x, y, np.ones_like(x)))

    def detrend(v):
        return v - plane @ np.linalg.lstsq(plane, v, rcond=None)[0]

    return spearmanr(proxy, phase).statistic, spearmanr(detrend(proxy), detrend(phase)).statistic


def main():
    pdf = PdfReader(ROOT / 'docs/TFM_Astrofisica.pdf')
    refs = [np.asarray(im.image.convert('RGB')) for page in pdf.pages[49:51]
            for im in page.images if im.name.endswith('.jpg')]
    if len(refs) != 4:
        raise ValueError('No se encontraron las cuatro capturas de WinRoddier')
    fig = Figure(figsize=(12, 8), facecolor='#fafafa')
    axes = fig.subplots(2, 4)
    for ax, rgb, number in zip(axes[0], refs, range(13, 17)):
        ax.imshow(rgb)
        ax.set_title(f'WinRoddier · Fig. {number}')
    for ax, (pair, t) in zip(axes[1], [(p, t) for t in (.5, .3) for p in PAIRS]):
        w, c, r, mask = reconstruct(pair, t)
        for number, rgb in enumerate(refs, 13):
            if t == (.3 if number == 14 else .5):
                full, residual = similarity(rgb, w, c, r)
                print(f'  Fig. {number}: ρ={full:.3f}, sin plano={residual:.3f}')
        ax.imshow(np.ma.array(w, mask=~mask), cmap='nipy_spectral')
        ax.set_title(f'{pair[0]} / {pair[1]} · umbral {t}')
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle('T150   /   Reconstrucción del frente de onda', fontsize=19, y=.96)
    fig.text(.5, .88, 'Referencias del TFM · pares 1, 1, 2 y 3', ha='center', fontsize=13)
    fig.text(.5, .49, 'PyRoddier · dos pares disponibles a dos umbrales', ha='center', fontsize=13)
    fig.text(.5, .065, 'Escalas de color independientes. Las columnas no implican correspondencia entre exposiciones.', ha='center')
    fig.subplots_adjust(left=.025, right=.975, top=.84, bottom=.10, hspace=.42, wspace=.1)
    fig.savefig(ROOT / 'docs/comparacion_tfm.png', dpi=140)


if __name__ == '__main__':
    main()
