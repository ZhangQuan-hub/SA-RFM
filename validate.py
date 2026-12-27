"""Unified, leakage-free evaluation pipeline for SA-RFM.

Guarantees symmetric post-processing:
- Predictions are clipped ONLY to the normalized training range [0, 1] (never clipped to
  the test patch's ground-truth [ref_min, ref_max] range).
- Both reference and prediction are de-normalized using training-region (data_min, data_range),
  then scaled linearly to the 0-255 metric scale of the reference patch without GT clipping.
- All metrics (PSNR, RMSE, ERGAS, SAM, SSIM) are computed on identical (C, H, W) arrays.
"""

import time

import numpy as np
import torch

from metrics import calc_ergas, calc_psnr, calc_rmse, calc_sam, calc_ssim
from SB.sb import ode_solve
from utils import four2three, to_var


def evaluate_prediction(
    test_list,
    model,
    method_name='SA-RFM',
    scale_ratio=4,
    dataset_name='Pavia',
    data_range=None,
    data_min=None,
    steps=1,
    output=None,
    inference_time=None,
):
    """Run SA-RFM ODE inference (if output is None) and compute leakage-free metrics."""
    test_ref, test_lr, test_hr = test_list
    if model is not None:
        model.eval()

    with torch.no_grad():
        ref = to_var(test_ref).detach()
        lr = to_var(test_lr).detach()
        hr = to_var(test_hr).detach()

        if output is not None:
            out = output
            if inference_time is None:
                inference_time = 0.0
        else:
            device = next(model.parameters()).device
            lr_dev = lr.to(device)
            hr_dev = hr.to(device)
            n_steps = steps or 1

            # Single warmup pass so one-time CUDA kernel init does not skew steady-state timing
            _ = ode_solve(model, lr_dev, hr_dev, steps=n_steps)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()

            out, _ = ode_solve(model, lr_dev, hr_dev, steps=n_steps)
            if isinstance(out, tuple):
                out = out[0]

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            inference_time = time.time() - t0

        ref_np = four2three(ref.detach().cpu().numpy())
        out_np = four2three(out.detach().cpu().numpy())

        # Leakage-free range clamping: clamp ONLY to normalized training range [0, 1]
        out_np = np.clip(out_np, 0.0, 1.0)

        # De-normalize using training-only (data_min, data_range)
        if data_range is not None and data_min is not None:
            ref_raw = ref_np * data_range + data_min
            out_raw = out_np * data_range + data_min
        else:
            ref_raw = ref_np
            out_raw = out_np

        # Linear mapping to 0-255 scale without clipping out_255 to GT [ref_min, ref_max]
        ref_min, ref_max = float(np.min(ref_raw)), float(np.max(ref_raw))
        if ref_max > ref_min:
            scale = 255.0 / (ref_max - ref_min)
            ref_255 = (ref_raw - ref_min) * scale
            out_255 = (out_raw - ref_min) * scale
        else:
            ref_255 = ref_raw
            out_255 = out_raw

        # Consistent (C, H, W) metric computation
        ref_chw = np.moveaxis(ref_255, -1, 0)
        out_chw = np.moveaxis(out_255, -1, 0)

        psnr = calc_psnr(ref_chw, out_chw)
        rmse = calc_rmse(ref_chw, out_chw)
        ergas = calc_ergas(ref_chw, out_chw, scale=scale_ratio)
        sam = calc_sam(ref_chw, out_chw)
        ssim = calc_ssim(ref_chw, out_chw, channel_axis=0, data_range=255.0)

        print(
            f"[{method_name} | {dataset_name}] "
            f"PSNR: {psnr:.4f} | SSIM: {ssim:.4f} | SAM: {sam:.4f} | "
            f"ERGAS: {ergas:.4f} | RMSE: {rmse:.4f} | Infer: {inference_time * 1000:.2f}ms"
        )

    return psnr, rmse, ergas, sam, ssim, out_np, inference_time


# Backward-compatible alias
validate = evaluate_prediction
