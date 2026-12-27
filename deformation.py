"""Apply geometric deformations and robustness degradations to hyperspectral / multispectral images.

Thread-safe deformation module for SA-RFM (zero plotting dependencies).

Supported geometric deformations (applied to LR-HSI source):
- Elastic deformation (Gaussian-smoothed displacement field, parameters: alpha, sigma)
- Homography deformation (perspective corner perturbation, parameter: MPO%)
- Turbulence deformation (Kolmogorov phase screen + PSF blur, parameter: D/r0)

Supported robustness degradations (optional):
- Group A (MSI distortion): msi_noise, msi_artifact, msi_misalign
- Group B (HSI extreme): hsi_occlusion, hsi_low_texture, hsi_spectral_var
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


RANDOM_SEED = 42

DEFORMATION_LEVELS = {
    'mild': {
        'elastic_alpha': 300,
        'elastic_sigma': 20,
        'homography_mpo': 5,
        'turbulence_dr0': 1.0,
    },
    'medium': {
        'elastic_alpha': 600,
        'elastic_sigma': 15,
        'homography_mpo': 10,
        'turbulence_dr0': 2.0,
    },
    'strong': {
        'elastic_alpha': 1000,
        'elastic_sigma': 17,
        'homography_mpo': 30,
        'turbulence_dr0': 3.0,
    },
}

DATASET_SEEDS = {
    'PaviaU': 100,
    'Pavia': 200,
    'IndianP': 300,
    'Botswana': 400,
    'Urban': 500,
    'Washington': 600,
    'dc': 600,
    'Chikusei': 700,
    'Xiongan': 800,
    'Xuzhou': 900,
    'Salinas_corrected': 1000,
    'Houston_HSI': 1100,
    'Houston': 1100,
    'CAVE': 1200,
}

MSI_DISTORTION_LEVELS = {
    'mild':   {'noise_sigma': 0.01, 'artifact_ratio': 0.05, 'misalign_px': 1},
    'medium': {'noise_sigma': 0.05, 'artifact_ratio': 0.15, 'misalign_px': 3},
    'strong': {'noise_sigma': 0.10, 'artifact_ratio': 0.30, 'misalign_px': 6},
}

HSI_EXTREME_LEVELS = {
    'mild':   {'occlusion_ratio': 0.10, 'blur_sigma': 3,  'spectral_var': 0.05},
    'medium': {'occlusion_ratio': 0.25, 'blur_sigma': 7,  'spectral_var': 0.20},
    'strong': {'occlusion_ratio': 0.50, 'blur_sigma': 15, 'spectral_var': 0.50},
}


def _make_rng(seed=None):
    """Create an isolated, thread-safe RandomState."""
    if seed is None:
        seed = RANDOM_SEED
    return np.random.RandomState(int(seed) % (2**32))


def get_dataset_seed(dataset_name):
    """Return a deterministic seed for a dataset."""
    if dataset_name in DATASET_SEEDS:
        return DATASET_SEEDS[dataset_name]
    if dataset_name is None:
        return RANDOM_SEED
    return sum((i + 1) * ord(ch) for i, ch in enumerate(str(dataset_name))) % (2**31)


def get_deformation_params(level='medium'):
    """Return geometric deformation parameters for the specified severity level."""
    if isinstance(level, str):
        key = level.lower().strip()
        if key in DEFORMATION_LEVELS:
            return DEFORMATION_LEVELS[key].copy()
    return DEFORMATION_LEVELS['medium'].copy()


# =============================================================================
# Geometric Deformations (H, W, C) -> (H, W, C)
# =============================================================================

def _generate_kolmogorov_phase_screen(size, Dr0, L0=100.0, seed=None):
    """Generate a 2D Kolmogorov turbulence phase screen using FFT."""
    rng = _make_rng(seed)
    fx = np.fft.fftfreq(size)
    fy = np.fft.fftfreq(size)
    FX, FY = np.meshgrid(fx, fy)
    F = np.sqrt(FX**2 + FY**2)
    F[0, 0] = 1e-10

    f0 = 1.0 / L0
    PSD = (F**2 + f0**2) ** (-11.0 / 6.0)
    PSD[0, 0] = 0.0
    PSD = PSD * (Dr0 ** (5.0 / 3.0) * 0.5)

    noise_complex = rng.randn(size, size) + 1j * rng.randn(size, size)
    phase_screen = np.real(np.fft.ifft2(noise_complex * np.sqrt(PSD)))
    phase_screen = phase_screen / (np.std(phase_screen) + 1e-8)
    phase_screen = phase_screen * Dr0 * 0.5
    return phase_screen.astype(np.float32)


def _apply_turbulence_blur(img, Dr0):
    """Apply isotropic Gaussian PSF blur representing turbulence seeing effects."""
    base_sigma = 0.3 + 0.4 * Dr0
    blurred = np.empty_like(img, dtype=np.float32)
    for band in range(img.shape[2]):
        blurred[:, :, band] = gaussian_filter(img[:, :, band], sigma=base_sigma)
    return blurred


def cv2_apply_chunked(img, fn, max_channels=64):
    """Apply a spatial OpenCV operation along channel chunks (<= max_channels)."""
    if img.ndim == 2:
        return fn(np.ascontiguousarray(img))
    c = img.shape[2]
    if c <= max_channels:
        out = fn(np.ascontiguousarray(img))
        return out[:, :, np.newaxis] if out.ndim == 2 else out
    chunks = []
    for start in range(0, c, max_channels):
        sub = np.ascontiguousarray(img[:, :, start:start + max_channels])
        out = fn(sub)
        if out.ndim == 2:
            out = out[:, :, np.newaxis]
        chunks.append(out)
    return np.concatenate(chunks, axis=2)


def turbulence_deformation(img, strength=None, Dr0=None, scale=50.0, seed=None, **kwargs):
    """Apply Kolmogorov atmospheric turbulence deformation to an (H, W, C) image."""
    del kwargs
    if Dr0 is None:
        Dr0 = strength / 2.0 if strength is not None else 2.0
    Dr0 = max(0.5, min(float(Dr0), 10.0))
    if seed is None:
        seed = RANDOM_SEED

    h, w, _ = img.shape
    img_f = img.astype(np.float32, copy=False)
    size = max(h, w)

    phase_x = _generate_kolmogorov_phase_screen(size, Dr0, L0=scale, seed=seed)[:h, :w]
    phase_y = _generate_kolmogorov_phase_screen(size, Dr0, L0=scale, seed=seed + 1)[:h, :w]

    displacement_scale = 0.8 * (Dr0 ** (5.0 / 6.0))
    x_coords, y_coords = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x_new = (x_coords + phase_x * displacement_scale).astype(np.float32)
    y_new = (y_coords + phase_y * displacement_scale).astype(np.float32)

    distorted = cv2_apply_chunked(
        img_f,
        lambda sub: cv2.remap(
            sub, x_new, y_new,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        ),
    )

    result = _apply_turbulence_blur(distorted, Dr0)
    return np.clip(result, 0.0, 1.0).astype(np.float32)


def elastic_deformation(img, alpha=600, sigma=15, seed=None, ref_size=None):
    """Apply smooth elastic deformation to an (H, W, C) image."""
    rng = _make_rng(seed)
    h, w, _ = img.shape

    base_sz = float(ref_size) if ref_size is not None else float(min(h, w))
    scale_factor = base_sz / 256.0
    effective_alpha = alpha * scale_factor

    dx = gaussian_filter(rng.rand(h, w) * 2.0 - 1.0, sigma) * effective_alpha
    dy = gaussian_filter(rng.rand(h, w) * 2.0 - 1.0, sigma) * effective_alpha

    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x_new = np.clip(x + dx, 0, w - 1).astype(np.float32)
    y_new = np.clip(y + dy, 0, h - 1).astype(np.float32)

    was_float = np.issubdtype(img.dtype, np.floating)
    img_work = img.astype(np.float32, copy=False) if was_float else (img.astype(np.float32) / 255.0)

    result = cv2_apply_chunked(
        img_work,
        lambda sub: cv2.remap(
            sub, x_new, y_new,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        ),
    )

    if not was_float:
        return (result * 255.0).clip(0, 255).astype(np.uint8)
    return np.clip(result, 0.0, 1.0).astype(np.float32)


def homography_deformation(img, mpo=10, strength=None, seed=None, ref_size=None):
    """Apply perspective (homography) deformation to an (H, W, C) image."""
    rng = _make_rng(seed)
    h, w, c = img.shape

    base_sz = float(ref_size) if ref_size is not None else float(min(h, w))
    if strength is not None:
        mpo_pixels = max(1, int(base_sz * float(strength)))
    else:
        mpo_pixels = max(1, int(base_sz * float(mpo) / 100.0))

    was_float = np.issubdtype(img.dtype, np.floating)
    img_work = img.astype(np.float32, copy=False) if was_float else img.copy()

    src_points = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    offsets = rng.uniform(-mpo_pixels, mpo_pixels, size=(4, 2)).astype(np.float32)
    dst_points = src_points + offsets

    H_mat = cv2.getPerspectiveTransform(src_points, dst_points)

    deformed_bands = [
        cv2.warpPerspective(
            img_work[:, :, band],
            H_mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        for band in range(c)
    ]
    result = np.stack(deformed_bands, axis=2)

    if was_float:
        return np.clip(result, 0.0, 1.0).astype(np.float32)
    return result


def apply_deformation(img, deform_type='elastic', level='medium', seed=None, dataset=None, ref_size=None):
    """Apply standardized geometric deformation to an (H, W, C) image.

    Derives an independent child seed after sampling random level/type so that
    deformation selection and spatial field draws are statistically decoupled.
    """
    if seed is None and dataset is not None:
        seed = get_dataset_seed(dataset)
    rng = _make_rng(seed)

    if level == 'random':
        level = str(rng.choice(['mild', 'medium', 'strong']))
    params = get_deformation_params(level)

    deform_type = (deform_type or 'elastic').lower().strip()
    if deform_type == 'mixed':
        deform_type = str(rng.choice(['elastic', 'homography', 'turbulence']))

    child_seed = int(rng.randint(0, 2**31 - 1))

    if deform_type == 'elastic':
        return elastic_deformation(
            img,
            alpha=params['elastic_alpha'],
            sigma=params['elastic_sigma'],
            seed=child_seed,
            ref_size=ref_size,
        )
    if deform_type == 'homography':
        return homography_deformation(
            img,
            mpo=params['homography_mpo'],
            seed=child_seed,
            ref_size=ref_size,
        )
    if deform_type == 'turbulence':
        return turbulence_deformation(
            img,
            Dr0=params['turbulence_dr0'],
            seed=child_seed,
        )
    return img.astype(np.float32, copy=True)


# =============================================================================
# Group A: MSI Distortion (Noise / Artifact / Misalignment)
# =============================================================================

def get_msi_distortion_params(level='medium'):
    key = level.lower().strip() if isinstance(level, str) else 'medium'
    return MSI_DISTORTION_LEVELS.get(key, MSI_DISTORTION_LEVELS['medium']).copy()


def msi_add_noise(msi, sigma=0.05, seed=None):
    rng = _make_rng(seed)
    noise = rng.randn(*msi.shape).astype(np.float32) * sigma
    return np.clip(msi.astype(np.float32, copy=False) + noise, 0.0, 1.0)


def msi_add_artifact(msi, ratio=0.15, seed=None):
    rng = _make_rng(seed)
    h, w, c = msi.shape
    result = msi.astype(np.float32, copy=True)
    n_lines = max(1, int(h * ratio))
    affected_rows = rng.choice(h, min(n_lines, h), replace=False)
    for row in affected_rows:
        stripe_type = str(rng.choice(['zero', 'shift', 'random']))
        if stripe_type == 'zero':
            result[row, :, :] = 0.0
        elif stripe_type == 'shift':
            neighbor = min(row + 1, h - 1) if row < h - 1 else max(row - 1, 0)
            offset = (rng.rand(1, w, c).astype(np.float32) - 0.5) * 0.3
            result[row, :, :] = np.clip(result[neighbor, :, :] + offset, 0.0, 1.0)
        else:
            result[row, :, :] = rng.rand(w, c).astype(np.float32)
    return result


def msi_add_misalignment(msi, shift_px=3, seed=None):
    """Apply guaranteed non-zero spatial shift when shift_px > 0."""
    rng = _make_rng(seed)
    h, w, _ = msi.shape
    shift_px = int(shift_px)
    if shift_px <= 0:
        return msi.astype(np.float32, copy=True)

    candidates = [
        (dx, dy)
        for dx in range(-shift_px, shift_px + 1)
        for dy in range(-shift_px, shift_px + 1)
        if not (dx == 0 and dy == 0)
    ]
    dx, dy = candidates[int(rng.randint(0, len(candidates)))]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    result = cv2.warpAffine(msi.astype(np.float32, copy=False), M, (w, h), borderMode=cv2.BORDER_REFLECT)
    if result.ndim == 2:
        result = result[:, :, np.newaxis]
    return result.astype(np.float32)


def apply_msi_distortion(msi, distortion_type='msi_noise', level='medium', seed=None, dataset=None):
    if seed is None and dataset is not None:
        seed = get_dataset_seed(dataset) + 2000
    params = get_msi_distortion_params(level)
    if distortion_type == 'msi_noise':
        return msi_add_noise(msi, sigma=params['noise_sigma'], seed=seed)
    if distortion_type == 'msi_artifact':
        return msi_add_artifact(msi, ratio=params['artifact_ratio'], seed=seed)
    if distortion_type == 'msi_misalign':
        return msi_add_misalignment(msi, shift_px=params['misalign_px'], seed=seed)
    print(f"Warning: unknown MSI distortion type '{distortion_type}', returning original")
    return msi


# =============================================================================
# Group B: HSI Extreme Degradation (Occlusion / Low Texture / Spectral Var)
# =============================================================================

def get_hsi_extreme_params(level='medium'):
    key = level.lower().strip() if isinstance(level, str) else 'medium'
    return HSI_EXTREME_LEVELS.get(key, HSI_EXTREME_LEVELS['medium']).copy()


def hsi_add_occlusion(hsi, ratio=0.25, seed=None):
    rng = _make_rng(seed)
    h, w, _ = hsi.shape
    result = hsi.astype(np.float32, copy=True)
    target_area = h * w * ratio
    covered = 0
    attempt = 0
    min_h, max_h = max(1, h // 10), max(2, h // 3)
    min_w, max_w = max(1, w // 10), max(2, w // 3)
    while covered < target_area and attempt < 100:
        bh = int(rng.randint(min_h, max(min_h + 1, max_h)))
        bw = int(rng.randint(min_w, max(min_w + 1, max_w)))
        by = int(rng.randint(0, max(1, h - bh + 1)))
        bx = int(rng.randint(0, max(1, w - bw + 1)))
        result[by:by + bh, bx:bx + bw, :] = 0.0
        covered += bh * bw
        attempt += 1
    return result


def hsi_add_low_texture(hsi, blur_sigma=7, seed=None):
    del seed
    result = np.empty_like(hsi, dtype=np.float32)
    ksize = max(3, int(blur_sigma * 4) | 1)
    for band in range(hsi.shape[2]):
        result[:, :, band] = cv2.GaussianBlur(
            hsi[:, :, band].astype(np.float32, copy=False), (ksize, ksize), blur_sigma
        )
    return result


def hsi_add_spectral_variation(hsi, var_range=0.20, seed=None):
    rng = _make_rng(seed)
    c = hsi.shape[2]
    gains = 1.0 + (rng.rand(1, 1, c).astype(np.float32) * 2.0 - 1.0) * var_range
    biases = (rng.rand(1, 1, c).astype(np.float32) * 2.0 - 1.0) * var_range * 0.25
    result = hsi.astype(np.float32, copy=False) * gains + biases
    return np.clip(result, 0.0, 1.0).astype(np.float32)


def apply_hsi_extreme(hsi, distortion_type='hsi_occlusion', level='medium', seed=None, dataset=None):
    if seed is None and dataset is not None:
        seed = get_dataset_seed(dataset) + 3000
    params = get_hsi_extreme_params(level)
    if distortion_type == 'hsi_occlusion':
        return hsi_add_occlusion(hsi, ratio=params['occlusion_ratio'], seed=seed)
    if distortion_type == 'hsi_low_texture':
        return hsi_add_low_texture(hsi, blur_sigma=params['blur_sigma'], seed=seed)
    if distortion_type == 'hsi_spectral_var':
        return hsi_add_spectral_variation(hsi, var_range=params['spectral_var'], seed=seed)
    print(f"Warning: unknown HSI extreme type '{distortion_type}', returning original")
    return hsi
