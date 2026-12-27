#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Official Training & Evaluation Entry Point for SA-RFM (Structure-Aware Riemannian Flow Matching).

End-to-end pipeline from raw hyperspectral data loading, non-rigid deformation simulation,
SA-RFM Riemannian flow matching training, ODE solving, to final metric evaluation
(PSNR, SSIM, SAM, ERGAS, RMSE) and checkpoint/output saving.
"""

import argparse
import copy
import csv
import json
import logging
import os
import random
import sys
import time
from pathlib import Path


def _early_set_gpu():
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    for i, tok in enumerate(sys.argv):
        if tok == '--gpu' and i + 1 < len(sys.argv):
            os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[i + 1]
            break
        if tok.startswith('--gpu='):
            os.environ['CUDA_VISIBLE_DEVICES'] = tok.split('=', 1)[1]
            break


_early_set_gpu()

import numpy as np
import scipy.io as scio
import torch

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data_loader_batch import build_datasets
from SB.sb import SAFMTrainer, build_safm_model
from utils import to_var
from validate import evaluate_prediction

logging.getLogger().setLevel(logging.WARNING)


# =============================================================================
# Dataset & Ablation Configurations
# =============================================================================

DATASET_CONFIGS = {
    'Pavia':      {'spectral_num': 102, 'msi_bands': 5, 'image_size': 128, 'scale_ratio': 4},
    'Urban':      {'spectral_num': 162, 'msi_bands': 5, 'image_size': 128, 'scale_ratio': 4},
    'CAVE':       {'spectral_num': 31,  'msi_bands': 3, 'image_size': 128, 'scale_ratio': 4},
    'Houston':    {'spectral_num': 144, 'msi_bands': 5, 'image_size': 128, 'scale_ratio': 4},
    'dc':         {'spectral_num': 191, 'msi_bands': 5, 'image_size': 128, 'scale_ratio': 4},
    'Washington': {'spectral_num': 191, 'msi_bands': 5, 'image_size': 128, 'scale_ratio': 4},
    'IndianP':    {'spectral_num': 200, 'msi_bands': 5, 'image_size': 64,  'scale_ratio': 4},
    'Botswana':   {'spectral_num': 145, 'msi_bands': 5, 'image_size': 128, 'scale_ratio': 4},
    'PaviaU':     {'spectral_num': 103, 'msi_bands': 5, 'image_size': 128, 'scale_ratio': 4},
    'Chikusei':   {'spectral_num': 128, 'msi_bands': 5, 'image_size': 128, 'scale_ratio': 4},
    'Xiongan':    {'spectral_num': 256, 'msi_bands': 5, 'image_size': 128, 'scale_ratio': 4},
    'Xuzhou':     {'spectral_num': 436, 'msi_bands': 5, 'image_size': 128, 'scale_ratio': 4},
}

DEFAULT_EVAL_DATASETS = ['Pavia', 'Urban', 'CAVE', 'Houston', 'dc']
DEFAULT_EVAL_DISTORTIONS = [
    ('elastic', 'medium'),
    ('homography', 'medium'),
    ('turbulence', 'medium'),
]

ABLATION_CONFIGS = {
    'full':      {'use_lrfm': True,  'use_lotd': True,  'description': 'L_RFM + L_OTD'},
    'lrfm_only': {'use_lrfm': True,  'use_lotd': False, 'description': 'L_RFM only (without L_OTD)'},
    'lotd_only': {'use_lrfm': False, 'use_lotd': True,  'description': 'L_OTD + standard L2 FM'},
    'none':      {'use_lrfm': False, 'use_lotd': False, 'description': 'Standard L2 FM only'},
}
DEFAULT_ABLATION_RUNS = ['lrfm_only', 'lotd_only', 'none']

TABLE6_METRIC_VARIANTS = {
    'euclidean': 'M = I (Euclidean)',
    'maximum':   'maximum max_c(I_c)',
    'average':   'average avg_c(I_c)',
    'isotropic': 'Isotropic Structure Metric',
    'scharr':    'Scharr Operator',
    'prewitt':   'Prewitt Operator',
    'ours':      'Ours (Anisotropic Sobel)',
}
DEFAULT_TABLE6_RUNS = ['euclidean', 'maximum', 'average', 'isotropic', 'scharr', 'prewitt', 'ours']

TABLE7_COST_VARIANTS = {
    'midpoint':      'Delta_u^T M(u + Delta_u/2) Delta_u',
    'path_integral': 'sum_i Delta_u_i^T M(x_i) Delta_u_i',
    'source':        'Delta_u^T M(u) Delta_u',
}
DEFAULT_TABLE7_RUNS = ['midpoint', 'path_integral', 'source']


def resolve_ablation_config(ablation: str, base_lambda_otd: float, base_use_riemannian: bool) -> dict:
    if ablation not in ABLATION_CONFIGS:
        raise ValueError(f"Unsupported ablation: {ablation}")
    cfg = ABLATION_CONFIGS[ablation]
    return {
        'name': ablation,
        'description': cfg['description'],
        'use_lrfm': cfg['use_lrfm'],
        'use_lotd': cfg['use_lotd'],
        'use_riemannian': bool(base_use_riemannian and cfg['use_lrfm']),
        'lambda_otd': float(base_lambda_otd) if cfg['use_lotd'] else 0.0,
    }


def set_global_seed(seed: int = 42):
    """Fix Python, NumPy, and PyTorch RNG seeds for deterministic reproducibility."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def resolve_output_dir(dataset_name, scale_ratio, args, experiment_tag=None):
    """Build collision-free output directory encoding distortion, robustness, and ablation tags."""
    parts = []
    if experiment_tag:
        parts.append(experiment_tag)
    if args.with_lr_defor and args.lr_deform_type != 'none' and args.experiment_group != 'clean_fusion':
        parts.append(f"{args.lr_deform_type}_{args.lr_deform_degree}")
    else:
        parts.append("none")
    if args.experiment_group != 'none':
        parts.append(f"{args.experiment_group}_{args.distortion_type}_{args.distortion_degree}")
    if args.backbone != 'ours':
        parts.append(f"backbone_{args.backbone}")
    if args.ablation != 'full' and not experiment_tag:
        parts.append(f"ablation_{args.ablation}")
    if args.table6_metric != 'ours' and not experiment_tag:
        parts.append(f"metric_{args.table6_metric}")
    if args.table7_cost != 'source' and not experiment_tag:
        parts.append(f"cost_{args.table7_cost}")
    if args.dim != 220:
        parts.append(f"dim{args.dim}")
    if abs(args.alpha - 1.0) > 1e-9:
        parts.append(f"a{args.alpha:g}")
    if abs(args.beta - 0.5) > 1e-9:
        parts.append(f"b{args.beta:g}")
    if abs(args.lambda_otd - 1.0) > 1e-9:
        parts.append(f"otd{args.lambda_otd:g}")
    if abs(args.metric_sigma - 1.0) > 1e-9 or args.metric_kernel != 5:
        parts.append(f"sig{args.metric_sigma:g}_k{args.metric_kernel}")
    if args.steps != 1 and not args.eval_only:
        parts.append(f"steps{args.steps}")

    output_base = "output_" + "_".join(parts)
    return os.path.join(args.output_root, output_base, "SAFM", dataset_name, f"{scale_ratio}x")


# =============================================================================
# Training & Evaluation Loops
# =============================================================================

def train_one_epoch(model, trainer, sampler, batches_per_epoch, device):
    model.train()
    totals = {'total': 0.0, 'rfm': 0.0, 'otd': 0.0}
    sampler.shuffle_batches()
    n_pre = len(sampler)

    for idx in range(batches_per_epoch):
        batch_lr, batch_hr, batch_msi = sampler[idx % n_pre]
        lr_hsi = to_var(batch_lr).to(device, non_blocking=True)
        hr_hsi = to_var(batch_hr).to(device, non_blocking=True)
        hr_msi = to_var(batch_msi).to(device, non_blocking=True)

        loss_dict = trainer.train_step(lr_hsi, hr_hsi, hr_msi)
        for k in totals:
            totals[k] += loss_dict[k]

    for k in totals:
        totals[k] /= max(1, batches_per_epoch)
    return totals


@torch.no_grad()
def evaluate_final_model(model, sampler, dataset_name, scale_ratio, steps=1):
    """Evaluate trained SA-RFM model ONCE at final epoch across all test cases."""
    model.eval()
    cases = sampler.get_eval_test_cases()

    case_results = []
    primary_output = None

    for idx, (tag, test_ref, test_lr, test_hr) in enumerate(cases):
        psnr, rmse, ergas, sam, ssim, out_hwc, infer_time = evaluate_prediction(
            test_list=(test_ref, test_lr, test_hr),
            model=model,
            method_name='SAFM',
            scale_ratio=scale_ratio,
            dataset_name=f"{dataset_name}:{tag}",
            data_range=sampler.data_range,
            data_min=sampler.data_min,
            steps=steps,
        )
        out_nchw = np.transpose(out_hwc, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
        if idx == 0:
            primary_output = out_nchw
        case_results.append({
            'tag': tag,
            'PSNR': float(psnr),
            'SSIM': float(ssim),
            'SAM': float(sam),
            'ERGAS': float(ergas),
            'RMSE': float(rmse),
            'InferTimeMs': float(infer_time * 1000.0),
            'output': out_nchw,
        })

    mean_metrics = {
        'PSNR': float(np.mean([r['PSNR'] for r in case_results])),
        'SSIM': float(np.mean([r['SSIM'] for r in case_results])),
        'SAM': float(np.mean([r['SAM'] for r in case_results])),
        'ERGAS': float(np.mean([r['ERGAS'] for r in case_results])),
        'RMSE': float(np.mean([r['RMSE'] for r in case_results])),
        'InferTimeMs': float(np.mean([r['InferTimeMs'] for r in case_results])),
    }
    return mean_metrics, case_results, primary_output


def run_experiment(dataset_name, args, experiment_tag=None):
    set_global_seed(args.seed)
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    cfg = DATASET_CONFIGS[dataset_name]
    n_bands = cfg['spectral_num']
    image_size = cfg['image_size']
    scale_ratio = cfg['scale_ratio']
    n_select_bands = cfg.get('msi_bands', 5)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    output_dir = resolve_output_dir(dataset_name, scale_ratio, args, experiment_tag=experiment_tag)
    os.makedirs(output_dir, exist_ok=True)

    log_prefix = "eval" if args.eval_only else "train"
    log_file = os.path.join(output_dir, f"{log_prefix}_{dataset_name}_SAFM.log")
    logger = logging.getLogger(f"run_{log_prefix}_{dataset_name}_SAFM")
    logger.setLevel(logging.INFO)
    for h in logger.handlers[:]:
        logger.removeHandler(h)
    fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    logger.addHandler(fh)
    logger.propagate = False

    print("=" * 72)
    print(f"Method: SA-RFM (backbone={args.backbone}) | Dataset: {dataset_name} | "
          f"Epochs: {args.epochs} | Batch: {args.batch_size} x {args.n_batches} | Device: {device}")
    print(f"Deform: with_lr_defor={args.with_lr_defor}, type={args.lr_deform_type}, degree={args.lr_deform_degree} | "
          f"Group: {args.experiment_group}/{args.distortion_type}/{args.distortion_degree}")
    print(f"Output: {output_dir}")
    print("=" * 72)

    sampler = build_datasets(
        root=args.data_root,
        dataset=dataset_name,
        size=image_size,
        n_select_bands=n_select_bands,
        scale_ratio=scale_ratio,
        batch_size=args.batch_size,
        n_batches=args.n_batches,
        with_lr_defor=args.with_lr_defor,
        lr_deform_type=args.lr_deform_type,
        lr_deform_degree=args.lr_deform_degree,
        experiment_group=args.experiment_group,
        distortion_type=args.distortion_type,
        distortion_degree=args.distortion_degree,
        border_margin=args.border_margin,
        eval_only=args.eval_only,
    )

    model = build_safm_model(
        backbone=args.backbone,
        hsi_channels=n_bands,
        msi_channels=n_select_bands,
        dim=args.dim,
        alpha=args.alpha,
        beta=args.beta,
        sigma=args.metric_sigma,
        kernel_size=args.metric_kernel,
        metric_variant=args.table6_metric,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count / 1e6:.4f}M")
    logger.info(
        f"Method=SAFM, Backbone={args.backbone}, Dataset={dataset_name}, "
        f"Params={param_count / 1e6:.4f}M, Epochs={args.epochs}, Batch={args.batch_size}x{args.n_batches}"
    )

    if args.checkpoint:
        if not os.path.isfile(args.checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
        try:
            state = torch.load(args.checkpoint, map_location=device, weights_only=True)
        except TypeError:
            state = torch.load(args.checkpoint, map_location=device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded checkpoint: {args.checkpoint} (missing={len(missing)}, unexpected={len(unexpected)})")

    total_train_time = None
    peak_gpu_mem_gb = None
    if not args.eval_only:
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01
        )

        ablation_cfg = resolve_ablation_config(args.ablation, args.lambda_otd, args.use_riemannian)
        trainer = SAFMTrainer(
            model=model,
            optimizer=optimizer,
            device=device,
            lambda_otd=ablation_cfg['lambda_otd'],
            use_riemannian=ablation_cfg['use_riemannian'],
            cost_approximation=args.table7_cost,
            path_integral_steps=args.path_integral_steps,
        )
        logger.info(
            f"SA-RFM config: seed={args.seed}, ablation={ablation_cfg['name']}, "
            f"metric={args.table6_metric}, cost={args.table7_cost}, "
            f"alpha={args.alpha}, beta={args.beta}, "
            f"lambda_otd={ablation_cfg['lambda_otd']}, steps={args.steps}"
        )

        train_losses = []
        t_start = time.time()
        for epoch in range(1, args.epochs + 1):
            ep_t0 = time.time()
            loss_dict = train_one_epoch(model, trainer, sampler, args.n_batches, device)
            scheduler.step()
            cur_lr = optimizer.param_groups[0]['lr']
            train_losses.append(loss_dict['total'])
            ep_time = time.time() - ep_t0

            if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
                loss_str = (
                    f"Total={loss_dict['total']:.5e} "
                    f"(RFM={loss_dict['rfm']:.5e}, OTD={loss_dict['otd']:.5e})"
                )
                print(f"Epoch {epoch:03d}/{args.epochs} | lr={cur_lr:.2e} | {loss_str} | {ep_time:.2f}s/ep")
                logger.info(f"Epoch {epoch:03d}/{args.epochs} | lr={cur_lr:.2e} | {loss_str} | {ep_time:.2f}s/ep")

        total_train_time = time.time() - t_start
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            peak_gpu_mem_gb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
        np.save(os.path.join(output_dir, 'train_losses.npy'), np.asarray(train_losses, dtype=np.float32))
        logger.info(f"Training completed in {total_train_time:.2f}s (PeakGPUMem={peak_gpu_mem_gb}GB)")

        final_pth_path = os.path.join(output_dir, f'{dataset_name}_SAFM_final.pth')
        torch.save(model.state_dict(), final_pth_path)
        print(f"Saved final checkpoint: {final_pth_path}")

    mean_metrics, case_results, primary_output = evaluate_final_model(
        model=model,
        sampler=sampler,
        dataset_name=dataset_name,
        scale_ratio=scale_ratio,
        steps=args.steps,
    )

    if args.eval_only:
        step_suffix = f"_steps{args.steps}" if args.steps != 1 else ""
        mat_stem = f"{dataset_name}_SAFM_eval{step_suffix}"
    else:
        mat_stem = f"{dataset_name}_SAFM_final"
    final_mat_path = os.path.join(output_dir, f"{mat_stem}.mat")
    if len(case_results) > 1 and dataset_name == 'CAVE':
        stacked_cave = np.concatenate([res['output'] for res in case_results], axis=0)
        scio.savemat(
            final_mat_path,
            {'hr_hsi': stacked_cave, 'scene_tags': np.array([r['tag'] for r in case_results], dtype=object)},
        )
    else:
        scio.savemat(final_mat_path, {'hr_hsi': primary_output})
        if len(case_results) > 1:
            for res in case_results:
                sub_mat = os.path.join(output_dir, f"{mat_stem}_{res['tag']}.mat")
                scio.savemat(sub_mat, {'hr_hsi': res['output']})
    print(f"Saved final output: {final_mat_path}")

    summary_payload = {
        'method': 'SAFM',
        'backbone': args.backbone,
        'dataset': dataset_name,
        'distortion': args.lr_deform_type if args.with_lr_defor else 'none',
        'degree': args.lr_deform_degree if args.with_lr_defor else 'none',
        'epochs': args.epochs,
        'steps': args.steps,
        'seed': args.seed,
        'params_M': round(param_count / 1e6, 4),
        'TrainTimeMin': round(total_train_time / 60.0, 2) if total_train_time is not None else None,
        'PeakGPUMemGB': peak_gpu_mem_gb,
        'output_dir': output_dir,
        **mean_metrics,
        'cases': [{k: v for k, v in r.items() if k != 'output'} for r in case_results],
    }
    metrics_json_name = f"{mat_stem}_metrics.json"
    with open(os.path.join(output_dir, metrics_json_name), 'w', encoding='utf-8') as mf:
        json.dump(summary_payload, mf, ensure_ascii=False, indent=2)

    logger.info("=== FINAL EVALUATION (EPOCH %d) ===", args.epochs)
    for res in case_results:
        logger.info(
            "Case[%s] PSNR=%.4f, SSIM=%.4f, SAM=%.4f, ERGAS=%.4f, RMSE=%.4f, Infer=%.2fms",
            res['tag'], res['PSNR'], res['SSIM'], res['SAM'], res['ERGAS'], res['RMSE'], res['InferTimeMs'],
        )
    logger.info(
        "MEAN PSNR=%.4f, SSIM=%.4f, SAM=%.4f, ERGAS=%.4f, RMSE=%.4f, Infer=%.2fms",
        mean_metrics['PSNR'], mean_metrics['SSIM'], mean_metrics['SAM'],
        mean_metrics['ERGAS'], mean_metrics['RMSE'], mean_metrics['InferTimeMs'],
    )
    print(
        f"[FINAL MEAN | SA-RFM | {dataset_name}] "
        f"PSNR={mean_metrics['PSNR']:.4f}, SSIM={mean_metrics['SSIM']:.4f}, "
        f"SAM={mean_metrics['SAM']:.4f}, ERGAS={mean_metrics['ERGAS']:.4f}, "
        f"RMSE={mean_metrics['RMSE']:.4f}, Infer={mean_metrics['InferTimeMs']:.2f}ms"
    )

    return {
        'method': 'SAFM',
        'dataset': dataset_name,
        'distortion': args.lr_deform_type if args.with_lr_defor else 'none',
        'degree': args.lr_deform_degree if args.with_lr_defor else 'none',
        'epochs': args.epochs,
        'steps': args.steps,
        'output_dir': output_dir,
        **mean_metrics,
    }


def _parse_csv(val):
    if not val:
        return []
    return [x.strip() for x in val.split(',') if x.strip()]


def _parse_distortions(val):
    if not val or val == 'all':
        return DEFAULT_EVAL_DISTORTIONS
    specs = []
    for item in _parse_csv(val):
        if ':' in item:
            t, d = item.split(':', 1)
        elif '_' in item:
            t, d = item.rsplit('_', 1)
        else:
            raise ValueError(f"Invalid distortion spec '{item}', expected type:degree or type_degree.")
        specs.append((t.strip(), d.strip()))
    return specs


def _save_summary(results, csv_path=None, json_path=None):
    if not results:
        return
    if csv_path:
        p = Path(csv_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"Saved summary CSV: {p}")
    if json_path:
        p = Path(json_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Saved summary JSON: {p}")


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description='SA-RFM: Structure-Aware Riemannian Flow Matching for Unregistered HSI-MSI Fusion'
    )
    parser.add_argument('--dataset', type=str, default='Pavia', choices=list(DATASET_CONFIGS.keys()),
                        help='Dataset name (default: Pavia)')
    parser.add_argument('--data_root', type=str, default=str(ROOT_DIR / 'data'),
                        help='Directory containing raw .mat datasets and srf/')
    parser.add_argument('--output_root', type=str, default=str(ROOT_DIR / 'outputs'),
                        help='Root directory for final checkpoints, predictions, and logs')

    # Training settings
    parser.add_argument('--epochs', type=int, default=200, help='Total training epochs (default: 200)')
    parser.add_argument('--batch_size', type=int, default=12, help='Batch size (default: 12)')
    parser.add_argument('--n_batches', type=int, default=48, help='Pre-sampled batches per epoch (default: 48)')
    parser.add_argument('--lr', type=float, default=1e-4, help='Initial learning rate (default: 1e-4)')
    parser.add_argument('--seed', type=int, default=42, help='Global random seed (default: 42)')
    parser.add_argument('--border_margin', type=int, default=8,
                        help='Minimum spatial gap between train patches and test crop')

    # Deformation & robustness protocol
    parser.add_argument('--with_lr_defor', action='store_true', default=True)
    parser.add_argument('--no_lr_defor', action='store_true', default=False)
    parser.add_argument('--lr_deform_type', type=str, default='elastic',
                        choices=['elastic', 'homography', 'turbulence', 'mixed', 'none'])
    parser.add_argument('--lr_deform_degree', type=str, default='medium',
                        choices=['mild', 'medium', 'strong', 'random'])
    parser.add_argument('--experiment_group', type=str, default='none',
                        choices=['none', 'clean_fusion', 'msi_distortion', 'hsi_extreme'])
    parser.add_argument('--distortion_type', type=str, default='none',
                        choices=['none', 'msi_noise', 'msi_artifact', 'msi_misalign',
                                 'hsi_occlusion', 'hsi_low_texture', 'hsi_spectral_var'])
    parser.add_argument('--distortion_degree', type=str, default='medium',
                        choices=['mild', 'medium', 'strong'])

    # SA-RFM hyperparameters & ablations
    parser.add_argument('--backbone', type=str, default='ours', choices=['ours', 'unet', 'resnet18', 'vit'])
    parser.add_argument('--dim', type=int, default=220)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=0.5)
    parser.add_argument('--metric_sigma', type=float, default=1.0)
    parser.add_argument('--metric_kernel', type=int, default=5)
    parser.add_argument('--lambda_otd', type=float, default=1.0)
    parser.add_argument('--use_riemannian', action='store_true', default=True)
    parser.add_argument('--no_riemannian', action='store_true', default=False)
    parser.add_argument('--steps', type=int, default=1, help='ODE integration steps (default: 1)')
    parser.add_argument('--ablation', type=str, default='full', choices=list(ABLATION_CONFIGS.keys()))
    parser.add_argument('--table6_metric', type=str, default='ours', choices=list(TABLE6_METRIC_VARIANTS.keys()))
    parser.add_argument('--table7_cost', type=str, default='source', choices=list(TABLE7_COST_VARIANTS.keys()))
    parser.add_argument('--path_integral_steps', type=int, default=4)

    # Batch evaluation & ablation runners
    parser.add_argument('--run_ablation_all', action='store_true', default=False)
    parser.add_argument('--run_table6', action='store_true', default=False)
    parser.add_argument('--run_table7', action='store_true', default=False)
    parser.add_argument('--run_table67_all', action='store_true', default=False)
    parser.add_argument('--eval_only', action='store_true', default=False)
    parser.add_argument('--eval_all', action='store_true', default=False)
    parser.add_argument('--eval_datasets', type=str, default=None)
    parser.add_argument('--eval_distortions', type=str, default=None)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--output_csv', type=str, default=None)
    parser.add_argument('--output_json', type=str, default=None)
    parser.add_argument('--gpu', type=str, default='0')
    return parser


def main():
    args = build_arg_parser().parse_args()
    if args.no_lr_defor:
        args.with_lr_defor = False
    if args.no_riemannian:
        args.use_riemannian = False

    results = []

    if args.eval_all:
        datasets = _parse_csv(args.eval_datasets) if args.eval_datasets else DEFAULT_EVAL_DATASETS
        distortions = _parse_distortions(args.eval_distortions)
        for ds in datasets:
            for d_type, d_deg in distortions:
                run_args = copy.copy(args)
                run_args.eval_only = True
                run_args.lr_deform_type = d_type
                run_args.lr_deform_degree = d_deg
                run_args.with_lr_defor = (d_type != 'none')
                out_dir = resolve_output_dir(ds, DATASET_CONFIGS[ds]['scale_ratio'], run_args)
                ckpt = args.checkpoint or os.path.join(out_dir, f"{ds}_SAFM_final.pth")
                if not os.path.isfile(ckpt):
                    print(f"[Skip] Missing checkpoint: {ckpt}")
                    continue
                run_args.checkpoint = ckpt
                results.append(run_experiment(ds, run_args))
        _save_summary(results, args.output_csv, args.output_json)
        return

    if args.run_ablation_all:
        for ablation_name in DEFAULT_ABLATION_RUNS:
            run_args = copy.copy(args)
            run_args.ablation = ablation_name
            results.append(run_experiment(args.dataset, run_args, experiment_tag=f"ablation_{ablation_name}"))
        _save_summary(results, args.output_csv, args.output_json)
        return

    if args.run_table6 or args.run_table7 or args.run_table67_all:
        if args.run_table6 or args.run_table67_all:
            for metric_name in DEFAULT_TABLE6_RUNS:
                run_args = copy.copy(args)
                run_args.table6_metric = metric_name
                run_args.table7_cost = 'source'
                run_args.ablation = 'full'
                results.append(run_experiment(args.dataset, run_args, experiment_tag=f"table6_{metric_name}"))
        if args.run_table7 or args.run_table67_all:
            for cost_name in DEFAULT_TABLE7_RUNS:
                run_args = copy.copy(args)
                run_args.table6_metric = 'ours'
                run_args.table7_cost = cost_name
                run_args.ablation = 'full'
                results.append(run_experiment(args.dataset, run_args, experiment_tag=f"table7_{cost_name}"))
        _save_summary(results, args.output_csv, args.output_json)
        return

    results.append(run_experiment(args.dataset, args))
    _save_summary(results, args.output_csv, args.output_json)


if __name__ == '__main__':
    main()
