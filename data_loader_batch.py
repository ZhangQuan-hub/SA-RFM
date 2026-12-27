"""Unified batch dataset builder for SA-RFM unregistered HSI-MSI registration and fusion.

Data-flow guarantees:
1. Leakage-free normalization: min/max statistics are computed STRICTLY from the
   training pixels (excluding the test region) before scaling to [0, 1].
2. Clean spatial trimming: trims edges only to multiples of scale_ratio (never drops
   an extra pixel when already divisible).
3. Strict spatial separation: training patches have zero pixel overlap with the test
   region (plus an optional border safety margin with automatic fallback).
4. Symmetric train/test degradation: both training and test LR-HSI undergo the exact
   same deformation -> GaussianBlur -> downsampling pipeline with deterministic seeds.
5. Seamless whole-image evaluation on CAVE (512x512 without patch grid seams) and full
   multi-case expansion for mixed/random distortion settings.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import random
import time

import cv2
import h5py
import numpy as np
import scipy.io as scio
import torch

from deformation import (
    apply_deformation,
    apply_hsi_extreme,
    apply_msi_distortion,
    cv2_apply_chunked,
    get_dataset_seed,
)


def _choose_deform_degree(degree):
    """Normalize severity level to one of: 'mild' | 'medium' | 'strong' | 'random'."""
    if degree is None:
        return 'medium'
    if isinstance(degree, str):
        d = degree.lower().strip()
        if d in ('mild', 'medium', 'strong', 'random'):
            return d
    try:
        val = float(degree)
        if val <= 1.0:
            return 'mild'
        if val <= 3.0:
            return 'medium'
        return 'strong'
    except (TypeError, ValueError):
        return 'medium'


def get_trimmed_shape_and_test_coords(raw_shape, dataset, size=128, scale_ratio=4):
    """Single source of truth for scene trimming and test-patch coordinates."""
    eff_size = 64 if dataset == 'IndianP' else int(size)
    w_trim = (raw_shape[0] // scale_ratio) * scale_ratio
    h_trim = (raw_shape[1] // scale_ratio) * scale_ratio

    if dataset == 'IndianP':
        w_str, w_end = 0, 64
        h_str, h_end = 0, 64
    elif dataset == 'Urban':
        w_str, w_end = 0, eff_size
        h_str, h_end = 0, eff_size
    elif dataset == 'Botswana':
        w_str, w_end = 561, 561 + 128
        h_str, h_end = 75, 75 + 128
    elif dataset == 'PaviaU':
        w_str, w_end = 210, 210 + 128
        h_str, h_end = 105, 105 + 128
    elif dataset == 'Pavia':
        w_str, w_end = 240, 240 + 128
        h_str, h_end = 416, 416 + 128
    else:
        w_str = (w_trim - eff_size) // 2
        h_str = (h_trim - eff_size) // 2
        w_end = w_str + eff_size
        h_end = h_str + eff_size

    return (w_trim, h_trim), (w_str, w_end, h_str, h_end), eff_size


def _compute_train_only_minmax(img_trimmed, test_coords):
    """Compute (min, max) strictly on training pixels outside test_coords."""
    w_str, w_end, h_str, h_end = test_coords
    width, height = img_trimmed.shape[:2]

    strips = []
    if w_str > 0:
        strips.append(img_trimmed[:w_str, :, :])
    if w_end < width:
        strips.append(img_trimmed[w_end:, :, :])
    if h_str > 0:
        strips.append(img_trimmed[w_str:w_end, :h_str, :])
    if h_end < height:
        strips.append(img_trimmed[w_str:w_end, h_end:, :])

    if not strips:
        return float(np.min(img_trimmed)), float(np.max(img_trimmed))

    min_val = min(float(np.min(s)) for s in strips)
    max_val = max(float(np.max(s)) for s in strips)
    return min_val, max_val


def _apply_lr_deformation(hr_hsi, deform_type='elastic', deform_degree='medium', seed=None, dataset=None, ref_size=None):
    """Apply geometric deformation ONLY to the HSI source used to generate LR-HSI."""
    if hr_hsi is None:
        return None

    dtype_str = (deform_type or 'elastic').lower().strip()
    if dtype_str == 'none':
        return hr_hsi.astype(np.float32, copy=True)

    if dtype_str not in ('elastic', 'homography', 'turbulence', 'mixed'):
        raise ValueError(
            f"Unsupported lr_deform_type='{deform_type}'. "
            "Expected one of: 'elastic', 'homography', 'turbulence', 'mixed', 'none'."
        )

    degree = _choose_deform_degree(deform_degree)
    hr_f32 = hr_hsi.astype(np.float32, copy=False)
    return apply_deformation(
        hr_f32,
        deform_type=dtype_str,
        level=degree,
        seed=seed,
        dataset=dataset,
        ref_size=ref_size,
    )


class DatasetBatchSampler:
    """Unified batch sampler with leakage-free normalization and symmetric train/test deformation."""

    def __init__(
        self,
        root='data',
        dataset=None,
        size=128,
        n_select_bands=5,
        scale_ratio=4,
        gaussian_kernel=5,
        sigma=2,
        batch_size=12,
        n_batches=48,
        with_lr_defor=True,
        lr_deform_type='elastic',
        lr_deform_degree='medium',
        lr_deform_seed=None,
        experiment_group='none',
        distortion_type='none',
        distortion_degree='medium',
        border_margin=8,
        eval_only=False,
    ):
        self.root = root
        self.dataset = dataset
        self.is_multi_scene = (dataset == 'CAVE')
        self.size = 64 if dataset == 'IndianP' else int(size)
        self.n_select_bands = 3 if dataset == 'CAVE' else n_select_bands
        self.scale_ratio = scale_ratio
        self.gaussian_kernel = gaussian_kernel
        self.sigma = sigma
        self.batch_size = batch_size
        self.n_batches = n_batches

        self.with_lr_defor = bool(with_lr_defor)
        self.lr_deform_type = (lr_deform_type or 'elastic').lower().strip()
        self.lr_deform_degree = _choose_deform_degree(lr_deform_degree)
        self.lr_deform_seed = lr_deform_seed
        self.base_seed = (
            int(lr_deform_seed) if lr_deform_seed is not None else get_dataset_seed(dataset)
        )

        self.experiment_group = (experiment_group or 'none').lower().strip()
        self.distortion_type = (distortion_type or 'none').lower().strip()
        self.distortion_degree = _choose_deform_degree(distortion_degree)
        self.border_margin = max(0, int(border_margin))
        self.eval_only = bool(eval_only)

        self._load_data()
        self._prepare_train_test_data()

        self.pre_sampled_batches = []
        self.pre_lr = None
        self.pre_hr = None
        self.pre_msi = None
        self._sample_perm = None
        if not self.eval_only:
            self._pre_sample_batches()
            pos_info = (
                f"train_scenes={len(self.train_cubes)}"
                if self.is_multi_scene
                else f"valid_positions={len(self.valid_positions)}"
            )
            print(
                f"Dataset {dataset} ready | deform={self._deform_summary()} | "
                f"{pos_info} | batches={len(self)} x {self.batch_size}"
            )
        else:
            print(
                f"Dataset {dataset} ready (eval_only) | deform={self._deform_summary()} | "
                f"test_cases={len(self.eval_test_cases)} | "
                f"test_ref={self.test_ref.shape}, test_lr={self.test_lr.shape}, test_hr={self.test_hr.shape}"
            )

    def _deform_enabled(self):
        return (
            self.with_lr_defor
            and self.lr_deform_type != 'none'
            and self.experiment_group != 'clean_fusion'
        )

    def _deform_summary(self):
        if not self._deform_enabled():
            if self.experiment_group != 'none' and self.distortion_type != 'none':
                return f"none+{self.experiment_group}:{self.distortion_type}({self.distortion_degree})"
            return 'none'
        base = f"{self.lr_deform_type}({self.lr_deform_degree})"
        if self.experiment_group != 'none' and self.distortion_type != 'none':
            base += f"+{self.experiment_group}:{self.distortion_type}({self.distortion_degree})"
        return base

    def _load_data(self):
        """Load raw HSI cube(s), trim cleanly, and normalize using TRAIN-ONLY min/max (zero leakage)."""
        if self.dataset == 'CAVE':
            self._load_cave_data()
            return

        if self.dataset == 'Pavia':
            raw = scio.loadmat(os.path.join(self.root, 'Pavia.mat'))['pavia']
        elif self.dataset == 'PaviaU':
            raw = scio.loadmat(os.path.join(self.root, 'PaviaU.mat'))['paviaU']
        elif self.dataset in ('dc', 'Washington'):
            dc_path = os.path.join(self.root, 'dc.mat')
            w_path = os.path.join(self.root, 'Washington.mat')
            if os.path.isfile(dc_path):
                raw = scio.loadmat(dc_path)['dc']
            else:
                raw = scio.loadmat(w_path)['Washington_DC']
            raw = np.maximum(raw, 0)
        elif self.dataset in ('Houston', 'Houston_HSI'):
            h_path = os.path.join(self.root, 'Houston.mat')
            if os.path.isfile(h_path):
                raw = scio.loadmat(h_path)['Houston']
            else:
                raw = scio.loadmat(os.path.join(self.root, 'Houston_HSI.mat'))['Houston_HSI']
        elif self.dataset == 'Salinas_corrected':
            raw = scio.loadmat(os.path.join(self.root, 'Salinas_corrected.mat'))['salinas_corrected']
        elif self.dataset == 'Urban':
            raw = scio.loadmat(os.path.join(self.root, 'Urban.mat'))['Y']
            raw = np.reshape(raw, (162, 307, 307))
            raw = np.transpose(raw, (2, 1, 0))
        elif self.dataset == 'IndianP':
            self.size = 64
            raw = scio.loadmat(os.path.join(self.root, 'Indian_pines_corrected.mat'))['indian_pines_corrected']
            raw = raw[:144, :144, :]
        elif self.dataset == 'Botswana':
            raw = scio.loadmat(os.path.join(self.root, 'Botswana.mat'))['Botswana']
        elif self.dataset == 'Xuzhou':
            raw = scio.loadmat(os.path.join(self.root, 'xuzhou.mat'))['xuzhou']
        elif self.dataset == 'Chikusei':
            with h5py.File(os.path.join(self.root, 'Chikusei.mat'), 'r') as mat:
                raw = np.transpose(mat['chikusei'][...])
        elif self.dataset == 'Xiongan':
            with h5py.File(os.path.join(self.root, 'xiongan.mat'), 'r') as mat:
                raw = np.transpose(mat['XiongAn'][...])
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset}")

        (w_trim, h_trim), test_coords, self.size = get_trimmed_shape_and_test_coords(
            raw.shape, self.dataset, size=self.size, scale_ratio=self.scale_ratio
        )
        raw_trimmed = raw[:w_trim, :h_trim, :]

        min_val, max_val = _compute_train_only_minmax(raw_trimmed, test_coords)
        data_range = max_val - min_val

        img = raw_trimmed.astype(np.float32, copy=True)
        img -= np.float32(min_val)
        img /= np.float32(data_range + 1e-8)

        self.data_min = min_val
        self.data_max = max_val
        self.data_range = data_range
        self.img = img
        self.img_cropped = img
        self.n_bands = img.shape[2]
        self._initial_test_coords = test_coords

        self._load_spectral_response()

        self.kernel_size = min(int(self.gaussian_kernel), 5)
        if self.kernel_size % 2 == 0:
            self.kernel_size += 1
        self.lr_size = self.size // self.scale_ratio
        self.target_size = (self.lr_size, self.lr_size)

    def _load_cave_data(self):
        """Load multi-scene CAVE dataset (20 train / 12 test scenes, 512x512x31 in [0, 1], Nikon D700 3-band SRF)."""
        cave_root = os.path.join(self.root, 'CAVE')
        train_dir = os.path.join(cave_root, 'train')
        test_dir = os.path.join(cave_root, 'test')
        if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
            raise FileNotFoundError(f"CAVE train/test directories not found under {cave_root}")

        def _load_cube(fp):
            md = scio.loadmat(fp)
            if 'Z_ori' in md:
                arr = md['Z_ori']
            else:
                k = next(x for x in md.keys() if not x.startswith('__') and isinstance(md[x], np.ndarray))
                arr = md[k]
            return np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)

        train_files = sorted(f for f in os.listdir(train_dir) if f.endswith('.mat'))
        test_files = sorted(f for f in os.listdir(test_dir) if f.endswith('.mat'))

        self.train_cubes = [] if self.eval_only else [_load_cube(os.path.join(train_dir, f)) for f in train_files]
        self.test_cubes = [_load_cube(os.path.join(test_dir, f)) for f in test_files]
        self.test_scene_names = [os.path.splitext(f)[0] for f in test_files]

        self.data_min = 0.0
        self.data_max = 1.0
        self.data_range = 1.0
        self.n_bands = self.test_cubes[0].shape[2]
        self.n_select_bands = 3
        self.img = None
        self.img_cropped = None
        self._initial_test_coords = (0, self.size, 0, self.size)

        self._load_spectral_response()

        self.kernel_size = min(int(self.gaussian_kernel), 5)
        if self.kernel_size % 2 == 0:
            self.kernel_size += 1
        self.lr_size = self.size // self.scale_ratio
        self.target_size = (self.lr_size, self.lr_size)

    def _load_spectral_response(self):
        """Load and column-normalize SRF (Nikon D700 3-band for CAVE; GF-1 5-band for remote sensing)."""
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        if self.dataset == 'CAVE':
            nikon_candidates = [
                os.path.join(self.root, 'srf', 'NikonD700_response_coefficient.mat'),
                os.path.join(pkg_dir, 'data', 'srf', 'NikonD700_response_coefficient.mat'),
                os.path.join('data', 'srf', 'NikonD700_response_coefficient.mat'),
            ]
            nikon_path = next((p for p in nikon_candidates if os.path.isfile(p)), None)
            if nikon_path is None:
                raise FileNotFoundError("NikonD700_response_coefficient.mat not found for CAVE dataset.")
            A = scio.loadmat(nikon_path)['A']  # (3, 31)
            R = np.transpose(A, (1, 0))        # (31, 3)
            if R.shape[0] != self.n_bands:
                R = self.sample_srf(R, self.n_bands)
            R = self.normalize(R)
            self.srf_matrix = R[:, :self.n_select_bands].astype(np.float32)
            return

        srf_candidates = [
            os.path.join(self.root, 'srf', 'gf1_srf.mat'),
            os.path.join(pkg_dir, 'data', 'srf', 'gf1_srf.mat'),
            os.path.join('data', 'srf', 'gf1_srf.mat'),
        ]
        srf_path = next((p for p in srf_candidates if os.path.isfile(p)), None)
        if srf_path is None:
            raise FileNotFoundError(
                "gf1_srf.mat not found. Expected under '<data_root>/srf/gf1_srf.mat' or 'data/srf/gf1_srf.mat'."
            )

        srf = scio.loadmat(srf_path)['srf']
        R = np.transpose(srf, (1, 0))  # [n_orig_bands, 5]
        R = self.sample_srf(R, self.n_bands)
        R = self.normalize(R)
        self.srf_matrix = R[:, :self.n_select_bands].astype(np.float32)

    def _simulate_msi(self, hr_hsi):
        """Generate clean HR-MSI (H, W, C_msi) from clean HR-HSI (H, W, C)."""
        h, w, c = hr_hsi.shape
        return np.matmul(hr_hsi.reshape(h * w, c), self.srf_matrix).reshape(h, w, -1).astype(np.float32)

    def _downsample_hsi(self, hr_hsi):
        """Apply identical Gaussian blur + bilinear downsampling to generate LR-HSI."""
        h, w = hr_hsi.shape[:2]
        out_w = max(1, w // self.scale_ratio)
        out_h = max(1, h // self.scale_ratio)

        def _blur_and_resize(sub):
            blurred = cv2.GaussianBlur(sub, (self.kernel_size, self.kernel_size), self.sigma)
            return cv2.resize(blurred, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

        lr = cv2_apply_chunked(hr_hsi.astype(np.float32, copy=False), _blur_and_resize)
        if lr.ndim == 2:
            lr = lr[:, :, np.newaxis]
        return lr.astype(np.float32)

    def _build_pair_from_hr_patch(self, hr_patch, seed, deform_type=None, deform_degree=None, ref_size=None):
        """Symmetric data generation pipeline shared by BOTH training and test sets."""
        hr_clean = hr_patch.astype(np.float32, copy=True)

        hr_msi = self._simulate_msi(hr_clean)
        if self.experiment_group == 'msi_distortion' and self.distortion_type != 'none':
            hr_msi = apply_msi_distortion(
                hr_msi,
                distortion_type=self.distortion_type,
                level=self.distortion_degree,
                seed=seed + 2000,
                dataset=self.dataset,
            )

        eff_type = self.lr_deform_type if deform_type is None else deform_type
        eff_degree = self.lr_deform_degree if deform_degree is None else deform_degree
        if self._deform_enabled() and eff_type != 'none':
            hr_deform = _apply_lr_deformation(
                hr_clean.copy(),
                deform_type=eff_type,
                deform_degree=eff_degree,
                seed=seed,
                dataset=self.dataset,
                ref_size=ref_size,
            )
        else:
            hr_deform = hr_clean.copy()

        if self.experiment_group == 'hsi_extreme' and self.distortion_type != 'none':
            hr_deform = apply_hsi_extreme(
                hr_deform,
                distortion_type=self.distortion_type,
                level=self.distortion_degree,
                seed=seed + 3000,
                dataset=self.dataset,
            )

        lr_hsi = self._downsample_hsi(hr_deform)
        return lr_hsi, hr_clean, hr_msi, hr_deform

    def _prepare_train_test_data(self):
        """Extract test region(s), generate test cases, and enumerate non-overlapping train coordinates."""
        if self.is_multi_scene:
            self._prepare_cave_train_test_data()
            return

        img = self.img_cropped
        width, height, _ = img.shape
        self.full_width = width
        self.full_height = height
        self.train_region_shape = img.shape

        w_str, w_end, h_str, h_end = self._initial_test_coords
        self.test_region_coords = {
            'hr': (w_str, w_end, h_str, h_end),
            'lr': (
                w_str // self.scale_ratio,
                w_end // self.scale_ratio,
                h_str // self.scale_ratio,
                h_end // self.scale_ratio,
            ),
        }

        test_hr_patch = img[w_str:w_end, h_str:h_end, :].copy()
        self.test_lr_clean = self._downsample_hsi(test_hr_patch)

        if self._deform_enabled():
            eval_types = (
                ['elastic', 'homography', 'turbulence']
                if self.lr_deform_type == 'mixed'
                else [self.lr_deform_type]
            )
            eval_degrees = (
                ['mild', 'medium', 'strong']
                if self.lr_deform_degree == 'random'
                else [self.lr_deform_degree]
            )
        else:
            eval_types = ['none']
            eval_degrees = ['none']

        self.eval_test_cases = []
        case_idx = 0
        for d_type in eval_types:
            for d_deg in eval_degrees:
                case_seed = self.base_seed + case_idx * 97
                lr_case, ref_case, hr_case, deform_case = self._build_pair_from_hr_patch(
                    test_hr_patch,
                    seed=case_seed,
                    deform_type=d_type,
                    deform_degree=d_deg,
                )
                tag = 'none' if d_type == 'none' else f"{d_type}_{d_deg}"
                self.eval_test_cases.append({
                    'tag': tag,
                    'deform_type': d_type,
                    'deform_degree': d_deg,
                    'test_ref': ref_case,
                    'test_lr': lr_case,
                    'test_hr': hr_case,
                    'test_ref_deform': deform_case,
                })
                case_idx += 1

        primary = self.eval_test_cases[0]
        self.test_lr = primary['test_lr']
        self.test_ref = primary['test_ref']
        self.test_hr = primary['test_hr']
        self.test_ref_deform = primary['test_ref_deform']

        if self.eval_only:
            self.valid_positions = []
            return

        default_step = self.size // 2 if (width * height > 1_000_000) else max(16, self.size // 4)
        candidate_steps = []
        for s in (default_step, max(16, self.size // 4), 16, 8, 4, 1):
            if s not in candidate_steps:
                candidate_steps.append(s)

        margin_candidates = [self.border_margin, 0] if self.border_margin > 0 else [0]
        self.valid_positions = []
        self.effective_border_margin = 0

        for margin in margin_candidates:
            for step in candidate_steps:
                positions = []
                for i in range(0, width - self.size + 1, step):
                    for j in range(0, height - self.size + 1, step):
                        overlaps = not (
                            (i + self.size + margin <= w_str)
                            or (i >= w_end + margin)
                            or (j + self.size + margin <= h_str)
                            or (j >= h_end + margin)
                        )
                        if not overlaps:
                            positions.append((i, j))
                if len(positions) >= 16 or (margin == 0 and step == 1):
                    self.valid_positions = positions
                    self.effective_border_margin = margin
                    break
            if self.valid_positions:
                break

        if not self.valid_positions:
            raise RuntimeError(
                f"No non-overlapping training positions found for dataset={self.dataset} "
                f"(scene={img.shape[:2]}, patch={self.size}, test=[{w_str}:{w_end}, {h_str}:{h_end}])."
            )

    def _prepare_cave_train_test_data(self):
        """Prepare all 12 full 512x512 CAVE test scenes as seamless whole-image pairs."""
        h, w, _ = self.test_cubes[0].shape
        self.full_width = h
        self.full_height = w
        self.train_region_shape = (h, w, self.n_bands)
        self.test_region_coords = {'hr': (0, h, 0, w), 'lr': (0, h // self.scale_ratio, 0, w // self.scale_ratio)}
        self.valid_positions = []
        self.effective_border_margin = 0

        if self._deform_enabled():
            eval_types = (
                ['elastic', 'homography', 'turbulence']
                if self.lr_deform_type == 'mixed'
                else [self.lr_deform_type]
            )
            eval_degrees = (
                ['mild', 'medium', 'strong']
                if self.lr_deform_degree == 'random'
                else [self.lr_deform_degree]
            )
        else:
            eval_types = ['none']
            eval_degrees = ['none']

        self.eval_test_cases = []
        case_idx = 0
        for d_type in eval_types:
            for d_deg in eval_degrees:
                for scene_idx, (scene_name, scene_cube) in enumerate(zip(self.test_scene_names, self.test_cubes)):
                    scene_seed = self.base_seed + case_idx * 1009 + scene_idx * 37
                    lr_full, ref_full, hr_full, _ = self._build_pair_from_hr_patch(
                        scene_cube,
                        seed=scene_seed,
                        deform_type=d_type,
                        deform_degree=d_deg,
                        ref_size=self.size,
                    )
                    deform_tag = 'none' if d_type == 'none' else f"{d_type}_{d_deg}"
                    self.eval_test_cases.append({
                        'tag': f"{scene_name}_{deform_tag}",
                        'scene_name': scene_name,
                        'deform_type': d_type,
                        'deform_degree': d_deg,
                        'is_tiled': False,
                        'full_ref': ref_full,
                        'test_ref': ref_full,
                        'test_lr': lr_full,
                        'test_hr': hr_full,
                    })
                case_idx += 1

        primary = self.eval_test_cases[0]
        self.test_ref = primary['test_ref']
        self.test_lr = primary['test_lr']
        self.test_hr = primary['test_hr']
        self.test_ref_deform = primary['test_ref']

    def _sample_single_batch(self, args):
        """Build one batch of (LR-HSI_deformed, HR-HSI_clean, HR-MSI_clean) tensors."""
        batch_idx, batch_positions = args
        batch_hsi_hr = np.empty((self.batch_size, self.size, self.size, self.n_bands), dtype=np.float32)
        batch_hsi_lr = np.empty((self.batch_size, self.lr_size, self.lr_size, self.n_bands), dtype=np.float32)
        batch_msi_hr = np.empty((self.batch_size, self.size, self.size, self.n_select_bands), dtype=np.float32)

        for sample_idx, pos in enumerate(batch_positions):
            if self.is_multi_scene:
                scene_idx, i, j = pos
                hr_patch = self.train_cubes[scene_idx][i:i + self.size, j:j + self.size, :]
            else:
                i, j = pos
                hr_patch = self.img_cropped[i:i + self.size, j:j + self.size, :]
            sample_seed = self.base_seed + 100000 + batch_idx * self.batch_size + sample_idx
            patch_lr, patch_hr, patch_msi, _ = self._build_pair_from_hr_patch(hr_patch, seed=sample_seed)
            batch_hsi_lr[sample_idx] = patch_lr
            batch_hsi_hr[sample_idx] = patch_hr
            batch_msi_hr[sample_idx] = patch_msi

        batch_hsi_lr_tensor = torch.from_numpy(batch_hsi_lr).permute(0, 3, 1, 2).contiguous()
        batch_hsi_hr_tensor = torch.from_numpy(batch_hsi_hr).permute(0, 3, 1, 2).contiguous()
        batch_msi_hr_tensor = torch.from_numpy(batch_msi_hr).permute(0, 3, 1, 2).contiguous()

        return batch_idx, (batch_hsi_lr_tensor, batch_hsi_hr_tensor, batch_msi_hr_tensor)

    def _pre_sample_batches(self):
        """Pre-sample all training pairs in parallel with deterministic thread-safe seeds."""
        print(
            f"Pre-sampling {self.n_batches} batches (batch_size={self.batch_size}, "
            f"deform={self._deform_summary()}, border_margin={self.effective_border_margin}px)..."
        )
        start_time = time.time()

        pos_rng = np.random.RandomState((self.base_seed + 50000) % (2**32))
        total_samples = self.n_batches * self.batch_size
        if self.is_multi_scene:
            n_scenes = len(self.train_cubes)
            h_sc, w_sc, _ = self.train_cubes[0].shape
            scene_ids = pos_rng.randint(0, n_scenes, size=total_samples)
            row_ids = pos_rng.randint(0, h_sc - self.size + 1, size=total_samples)
            col_ids = pos_rng.randint(0, w_sc - self.size + 1, size=total_samples)
            all_positions = list(zip(scene_ids.tolist(), row_ids.tolist(), col_ids.tolist()))
        else:
            positions_array = np.array(self.valid_positions)
            indices = pos_rng.randint(0, len(positions_array), size=total_samples)
            all_positions = positions_array[indices].tolist()

        batch_args = [
            (batch_idx, all_positions[batch_idx * self.batch_size:(batch_idx + 1) * self.batch_size])
            for batch_idx in range(self.n_batches)
        ]

        tmp_batches = [None] * self.n_batches
        max_workers = min(16, max(1, os.cpu_count() or 8), max(1, self.n_batches))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_batch = {
                executor.submit(self._sample_single_batch, arg): arg[0] for arg in batch_args
            }
            for future in as_completed(future_to_batch):
                idx, batch_data = future.result()
                tmp_batches[idx] = batch_data

        self.pre_lr = torch.cat([b[0] for b in tmp_batches], dim=0).contiguous()
        self.pre_hr = torch.cat([b[1] for b in tmp_batches], dim=0).contiguous()
        self.pre_msi = torch.cat([b[2] for b in tmp_batches], dim=0).contiguous()
        self._sample_perm = torch.arange(self.pre_lr.shape[0], dtype=torch.long)
        self.pre_sampled_batches = []

        elapsed = time.time() - start_time
        print(f"Pre-sampling completed in {elapsed:.2f}s ({self.n_batches} batches, {self.pre_lr.shape[0]} samples).")

    def __len__(self):
        return self.n_batches if self.pre_lr is not None else 0

    def __getitem__(self, idx):
        start = (idx % self.n_batches) * self.batch_size
        sel = self._sample_perm[start:start + self.batch_size]
        return self.pre_lr[sel], self.pre_hr[sel], self.pre_msi[sel]

    def shuffle_batches(self):
        """Shuffle all pre-sampled training pairs across batch boundaries between epochs."""
        if self.pre_lr is not None:
            self._sample_perm = torch.randperm(self.pre_lr.shape[0])

    def sample_batch(self, idx=None):
        if idx is None:
            idx = random.randint(0, max(0, len(self) - 1))
        return self[idx]

    def get_test_data(self):
        """Return primary (test_ref, test_lr, test_hr) in [1, C, H, W] format."""
        test_ref = torch.from_numpy(self.test_ref).permute(2, 0, 1).unsqueeze(0).contiguous()
        test_lr = torch.from_numpy(self.test_lr).permute(2, 0, 1).unsqueeze(0).contiguous()
        test_hr = torch.from_numpy(self.test_hr).permute(2, 0, 1).unsqueeze(0).contiguous()
        return test_ref, test_lr, test_hr

    def get_eval_test_cases(self):
        """Return list of (tag, test_ref, test_lr, test_hr) tensors in [1, C, H, W] format."""
        cases = []
        for item in self.eval_test_cases:
            test_ref = torch.from_numpy(item['test_ref']).permute(2, 0, 1).unsqueeze(0).contiguous()
            test_lr = torch.from_numpy(item['test_lr']).permute(2, 0, 1).unsqueeze(0).contiguous()
            test_hr = torch.from_numpy(item['test_hr']).permute(2, 0, 1).unsqueeze(0).contiguous()
            cases.append((item['tag'], test_ref, test_lr, test_hr))
        return cases

    @staticmethod
    def sample_srf(srf, bands):
        total_bands = srf.shape[0]
        indices = np.linspace(0, total_bands - 1, bands, dtype=int)
        return srf[indices, :]

    @staticmethod
    def normalize(matrix):
        column_sums = matrix.sum(axis=0, keepdims=True)
        column_sums[column_sums == 0] = 1.0
        return matrix / column_sums


def build_datasets(
    root='data',
    dataset=None,
    size=128,
    n_select_bands=5,
    scale_ratio=4,
    gaussian_kernel=5,
    divation=2,
    batch_size=12,
    n_batches=48,
    with_lr_defor=True,
    lr_deform_type='elastic',
    lr_deform_degree='medium',
    lr_deform_seed=None,
    experiment_group='none',
    distortion_type='none',
    distortion_degree='medium',
    border_margin=8,
    eval_only=False,
):
    """Build unified DatasetBatchSampler for SA-RFM."""
    return DatasetBatchSampler(
        root=root,
        dataset=dataset,
        size=size,
        n_select_bands=n_select_bands,
        scale_ratio=scale_ratio,
        gaussian_kernel=gaussian_kernel,
        sigma=divation,
        batch_size=batch_size,
        n_batches=n_batches,
        with_lr_defor=with_lr_defor,
        lr_deform_type=lr_deform_type,
        lr_deform_degree=lr_deform_degree,
        lr_deform_seed=lr_deform_seed,
        experiment_group=experiment_group,
        distortion_type=distortion_type,
        distortion_degree=distortion_degree,
        border_margin=border_margin,
        eval_only=eval_only,
    )
