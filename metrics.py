"""Unified evaluation metrics for hyperspectral-multispectral registration and fusion."""

import warnings
import numpy as np
import torch

try:
    from skimage.metrics import structural_similarity as compare_ssim
except ImportError:
    from scipy.ndimage import uniform_filter

    def compare_ssim(img_tgt, img_fus, channel_axis=0, data_range=255.0, win_size=7):
        """Pure-SciPy fallback SSIM (Wang et al. 2004) when scikit-image is unavailable."""
        a = np.asarray(img_tgt, dtype=np.float64)
        b = np.asarray(img_fus, dtype=np.float64)
        if a.ndim == 2:
            a = a[np.newaxis, ...]
            b = b[np.newaxis, ...]
        else:
            a = np.moveaxis(a, channel_axis, 0)
            b = np.moveaxis(b, channel_axis, 0)
        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        scores = []
        for ch in range(a.shape[0]):
            x, y = a[ch], b[ch]
            mx = uniform_filter(x, size=win_size)
            my = uniform_filter(y, size=win_size)
            uxx = uniform_filter(x * x, size=win_size) - mx * mx
            uyy = uniform_filter(y * y, size=win_size) - my * my
            uxy = uniform_filter(x * y, size=win_size) - mx * my
            num = (2.0 * mx * my + c1) * (2.0 * uxy + c2)
            den = (mx * mx + my * my + c1) * (uxx + uyy + c2)
            scores.append(float(np.mean(num / den)))
        return float(np.mean(scores))

warnings.filterwarnings("ignore")


def calc_ergas(img_tgt, img_fus, scale=4):
    """Compute ERGAS on (C, H, W) arrays."""
    img_tgt = np.squeeze(img_tgt)
    img_fus = np.squeeze(img_fus)
    img_tgt = img_tgt.reshape(img_tgt.shape[0], -1)
    img_fus = img_fus.reshape(img_fus.shape[0], -1)

    rmse = np.mean((img_tgt - img_fus) ** 2, axis=1) ** 0.5
    mean = np.mean(img_tgt, axis=1)

    valid = np.abs(mean) > 1e-8
    if not np.any(valid):
        return 0.0
    ergas = np.mean((rmse[valid] / mean[valid]) ** 2)
    ergas = 100.0 / scale * (ergas ** 0.5)
    return float(ergas)


def calc_psnr(img_tgt, img_fus):
    """Compute global PSNR in dB."""
    mse = float(np.mean((img_tgt - img_fus) ** 2))
    img_max = float(np.max(img_tgt))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((img_max ** 2) / mse))


def calc_rmse(img_tgt, img_fus):
    """Compute global RMSE."""
    return float(np.sqrt(np.mean((img_tgt - img_fus) ** 2)))


def calc_sam(img_tgt, img_fus):
    """Compute Spectral Angle Mapper (SAM) in degrees on (C, H, W) arrays."""
    img_tgt = np.squeeze(img_tgt)
    img_fus = np.squeeze(img_fus)
    img_tgt = img_tgt.reshape(img_tgt.shape[0], -1)
    img_fus = img_fus.reshape(img_fus.shape[0], -1)

    tgt_max = np.max(img_tgt)
    fus_max = np.max(img_fus)
    if tgt_max > 0:
        img_tgt = img_tgt / tgt_max
    if fus_max > 0:
        img_fus = img_fus / fus_max

    A = np.sqrt(np.sum(img_tgt ** 2, axis=0))
    B = np.sqrt(np.sum(img_fus ** 2, axis=0))
    AB = np.sum(img_tgt * img_fus, axis=0)

    eps = 1e-8
    cos_theta = np.clip(AB / (A * B + eps), -1.0, 1.0)
    sam_rad = np.arccos(cos_theta)
    sam_rad = sam_rad[~np.isnan(sam_rad)]
    if len(sam_rad) == 0:
        return 0.0
    return float(np.mean(sam_rad) * 180.0 / np.pi)


def calc_ssim(img_tgt, img_fus, channel_axis=0, data_range=255.0):
    """Compute mean SSIM across spectral channels."""
    return float(compare_ssim(img_tgt, img_fus, channel_axis=channel_axis, data_range=data_range))


def calc_scc(img_ref, img_fus):
    """Compute Spectral Correlation Coefficient (sCC) on (C, H, W) arrays."""
    if isinstance(img_ref, torch.Tensor):
        img_ref = img_ref.detach().cpu().numpy()
    if isinstance(img_fus, torch.Tensor):
        img_fus = img_fus.detach().cpu().numpy()
    img_ref = np.squeeze(img_ref)
    img_fus = np.squeeze(img_fus)
    ref_flat = img_ref.reshape(img_ref.shape[0], -1)
    fus_flat = img_fus.reshape(img_fus.shape[0], -1)

    ref_centered = ref_flat - np.mean(ref_flat, axis=1, keepdims=True)
    fus_centered = fus_flat - np.mean(fus_flat, axis=1, keepdims=True)
    num = np.sum(ref_centered * fus_centered, axis=1)
    den = np.sqrt(np.sum(ref_centered ** 2, axis=1)) * np.sqrt(np.sum(fus_centered ** 2, axis=1))
    valid = den >= 1e-10
    corr = np.where(valid, num / (den + 1e-10), 0.0)
    return float(np.mean(corr))
