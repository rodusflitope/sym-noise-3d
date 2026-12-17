#!/usr/bin/env python3
"""
eval_oracle_multiplane.py — Oracle-plane diagnostic evaluation for dynamic multi-plane DiT models
(Joint Orthogonal 3p and Joint Dihedral 6p).

Addresses Review v2 §1.5 Option (a):
  - Samples multi-plane checkpoints using TrueJointSymmetricDDPM_Sampler.sample_with_fixed_planes()
    with exact Ground Truth symmetry planes (k and plane parameters from the test split cache)
    and exact training crop lengths (N_crop = 2048 // 2^k, matching HomogeneousClassBatchSampler).
  - Separates the train-vs-inference sequence-length confound (1024/512/... vs 2048) and plane-estimation
    failure from multi-plane training/cropping degradation itself.
  - Computes full 1-NNA, COV, MMD (CD & EMD) and canonical X-axis NSCD (plus per-k breakdown).

Usage (from inside sym-noise-3d/):
    python scripts/eval_oracle_multiplane.py \
        --ckpt runs_final_big/pt_true_joint_relative_orthogonal_big_s0_e2f72215/best.pt \
        --data_root /data/rtapiag/ShapeNetCore \
        --out_dir results_review_v2/exp_d_oracle_multiplane
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from torch.utils.data import Subset

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import ShapeNetDataset
from src.eval import SEAM_MODE_PRESETS, load_checkpoint
from src.metrics import compute_all_metrics, compute_nscd
from src.models import build_model
from src.samplers import TrueJointSymmetricDDPM_Sampler, build_sampler
from src.schedulers import build_beta_schedule, build_noise_type
from src.utils.checkpoint import load_ckpt_config
from src.utils.common import get_device, load_cfg, set_seed
from src.utils.symmetry_planes import reconstruct_from_fundamental_domain, resample_point_cloud


def _normalize_pc(pc: torch.Tensor) -> torch.Tensor:
    centroid = pc.mean(dim=1, keepdim=True)
    pc = pc - centroid
    dist = torch.sqrt((pc ** 2).sum(dim=2, keepdim=True)).max(dim=1, keepdim=True)[0]
    dist[dist < 1e-8] = 1.0
    return pc / dist


def _resolve_path(path_str: str, fallbacks: list[str]) -> str:
    if path_str and pathlib.Path(path_str).exists():
        return path_str
    for fb in fallbacks:
        if fb and pathlib.Path(fb).exists():
            return fb
    raise FileNotFoundError(f"Could not find path '{path_str}' (tried fallbacks: {fallbacks})")


def _load_cfg(ckpt_path: pathlib.Path, cfg_override: str | None) -> dict[str, Any]:
    if cfg_override:
        return load_cfg(cfg_override)
    cfg = load_ckpt_config(str(ckpt_path))
    if cfg is not None:
        return cfg
    run_dir = ckpt_path.parent
    if (run_dir / "config.yaml").exists():
        return load_cfg(str(run_dir / "config.yaml"))
    if (run_dir / "training_history.json").exists():
        with open(run_dir / "training_history.json", "r", encoding="utf-8") as f:
            hist = json.load(f)
        if isinstance(hist, dict) and isinstance(hist.get("config"), dict):
            return hist["config"]
    raise ValueError(f"Could not resolve config for {ckpt_path}")


@torch.no_grad()
def run_oracle_eval(args: argparse.Namespace) -> None:
    ckpt_path = pathlib.Path(args.ckpt)
    if ckpt_path.is_dir():
        ckpt_path = ckpt_path / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    run_dir = ckpt_path.parent
    cfg = copy.deepcopy(_load_cfg(ckpt_path, args.cfg))

    # Apply exact-length seam mode (default 'fps' -> half_buffer_factor=1.0, filter_seam=False)
    # so N_gen = 2048 // 2^k matches training crop lengths exactly (including 2048 for k=0).
    seam_mode = args.seam_mode.lower()
    if seam_mode != "default":
        cfg.setdefault("joint_symmetry", {})
        cfg["joint_symmetry"].update(SEAM_MODE_PRESETS[seam_mode])

    seed = int(args.seed) if args.seed is not None else int(cfg.get("seed", 0))
    set_seed(seed)
    device = get_device(args.device)

    num_points = int(cfg["train"]["num_points"])
    data_cfg = copy.deepcopy(cfg.get("data", {}))
    data_root = _resolve_path(
        args.data_root or str(data_cfg.get("root_dir", "data/ShapeNetCore")),
        ["data/ShapeNetCore", "../data/ShapeNetCore", "/data/rtapiag/ShapeNetCore"],
    )
    cache_path_cfg = str(data_cfg.get("symmetry_plane_cache_path", ""))
    cache_path = _resolve_path(
        args.symmetry_cache or cache_path_cfg,
        [
            cache_path_cfg,
            str(REPO_ROOT / cache_path_cfg) if cache_path_cfg else "",
        ],
    )

    splits_path = run_dir / "splits.json"
    if not splits_path.exists():
        raise FileNotFoundError(f"Missing splits.json in {run_dir}")
    with open(splits_path, "r", encoding="utf-8") as f:
        test_indices = json.load(f)["test"]

    print(f"[oracle] Checkpoint : {ckpt_path}")
    print(f"[oracle] Data root  : {data_root}")
    print(f"[oracle] Sym cache  : {cache_path}")
    print(f"[oracle] Seam mode  : {seam_mode} ({cfg.get('joint_symmetry', {}).get('half_buffer_factor')}x buffer, "
          f"filter={cfg.get('joint_symmetry', {}).get('filter_seam_before_reflection')}, "
          f"resample={cfg.get('joint_symmetry', {}).get('seam_resample_method')})")
    print(f"[oracle] Test split : {len(test_indices)} shapes | seed={seed}")

    # Load test shapes with GT symmetry planes AND full 2048-pt GT clouds
    # (1) Dataset with symmetry labels to extract exact oracle planes & active masks
    ds_planes_full = ShapeNetDataset(
        root_dir=data_root,
        num_points=num_points,
        max_models=None,
        categories=data_cfg.get("categories", ["table"]),
        augment=False,
        symmetry_axis=int(data_cfg.get("symmetry_axis", 0)),
        use_symmetry_plane_labels=True,
        symmetry_plane_cache_path=cache_path,
        symmetry_plane_cache_required=True,
        use_symmetry_classes=True,
        symmetry_plane_score_threshold=float(data_cfg.get("symmetry_plane_score_threshold", 0.003)),
        symmetry_plane_balance_threshold=data_cfg.get("symmetry_plane_balance_threshold", 0.01),
        num_symmetry_planes=int(data_cfg.get("num_symmetry_planes", 3)),
        apply_canonical_symmetry_translation=bool(data_cfg.get("apply_canonical_symmetry_translation", True)),
        train_sample_symmetric_from_gt=False,
        return_fundamental_domain=False,
    )
    # (2) Standard un-translated 2048-pt GT dataset matching src/eval.py reference set
    ds_gt_full = ShapeNetDataset(
        root_dir=data_root,
        num_points=num_points,
        max_models=None,
        categories=data_cfg.get("categories", ["table"]),
        augment=False,
    )

    test_subset_planes = Subset(ds_planes_full, test_indices)
    test_subset_gt = Subset(ds_gt_full, test_indices)
    n_eval = len(test_indices) if args.num_samples is None else min(int(args.num_samples), len(test_indices))

    # Group test indices by exact symmetry class bitmask so every batch shares identical k and N_crop
    oracle_planes_all: list[torch.Tensor] = []
    oracle_k_all: list[int] = []
    class_to_pos: dict[int, list[int]] = defaultdict(list)
    gt_list: list[torch.Tensor] = []

    print(f"[oracle] Extracting GT planes and reference clouds for {n_eval} test shapes...")
    for pos in range(n_eval):
        item = test_subset_planes[pos]
        gt_item = test_subset_gt[pos]
        gt_pts = gt_item["points"] if isinstance(gt_item, dict) else gt_item
        gt_list.append(gt_pts)

        planes = item["symmetry_plane"].float()        # (M, 4)
        mask = item["symmetry_plane_mask"].float()     # (M,)
        # Zero out inactive plane slots exactly as training does
        planes_masked = planes * mask.unsqueeze(-1)
        k = int((mask > 0.5).sum().item())
        cls_id = 0
        for m_idx in range(mask.numel()):
            if float(mask[m_idx].item()) > 0.5:
                cls_id |= (1 << m_idx)

        oracle_planes_all.append(planes_masked)
        oracle_k_all.append(k)
        class_to_pos[cls_id].append(pos)

    k_hist = defaultdict(int)
    for k in oracle_k_all:
        k_hist[k] += 1
    print(f"[oracle] Test split k distribution: {dict(sorted(k_hist.items()))}")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{run_dir.name}_oracle_{seam_mode}_n{n_eval}_seed{seed}"
    samples_cache = out_dir / f"{tag}_samples.pt"

    if samples_cache.exists() and not args.force_resample:
        print(f"[oracle] Loading cached oracle samples from {samples_cache}")
        gen = torch.load(samples_cache, map_location="cpu", weights_only=True)
        infer_time_s = None
    else:
        model = build_model(cfg).to(device)
        prefer_ema = bool((cfg.get("ema", {}) or {}).get("use", False))
        load_checkpoint(model, str(ckpt_path), device, prefer_ema=prefer_ema)
        model.eval()

        betas, alphas, alpha_bars = build_beta_schedule(cfg, device)
        noise_type = build_noise_type(cfg)
        base_sampler = build_sampler(cfg, betas, alphas, alpha_bars, noise_type=noise_type)
        tj_sampler = TrueJointSymmetricDDPM_Sampler(base_sampler)

        batch_size_eval = int(args.batch_size)
        gen = torch.empty((n_eval, num_points, 3), dtype=torch.float32)

        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        for cls_id, positions in sorted(class_to_pos.items()):
            k_cls = oracle_k_all[positions[0]]
            n_crop = max(1, num_points // (2 ** k_cls))
            print(f"[oracle] Sampling class={cls_id} (k={k_cls}, N_crop={n_crop}): {len(positions)} shapes...")
            for start in range(0, len(positions), batch_size_eval):
                batch_pos = positions[start : start + batch_size_eval]
                curr_n = len(batch_pos)
                target_planes = torch.stack([oracle_planes_all[p] for p in batch_pos], dim=0).to(device)

                curr_samples, _ = tj_sampler.sample_with_fixed_planes(
                    model=model,
                    cfg=cfg,
                    target_planes=target_planes,
                    num_samples=curr_n,
                    num_points=num_points,
                    device=device,
                    alpha_bars=alpha_bars,
                )
                curr_cpu = curr_samples.detach().cpu().float()
                for local_idx, global_pos in enumerate(batch_pos):
                    gen[global_pos] = curr_cpu[local_idx]

        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize()
        infer_time_s = float(time.perf_counter() - t0)
        torch.save(gen, samples_cache)
        print(f"[oracle] Saved {n_eval} oracle samples to {samples_cache} ({infer_time_s:.1f}s total, {infer_time_s*1000.0/n_eval:.1f} ms/shape)")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gt = torch.stack(gt_list[:n_eval], dim=0).to(device=device, dtype=torch.float32)
    gen_dev = gen[:n_eval].to(device=device, dtype=torch.float32)
    gt = _normalize_pc(gt)
    gen_dev = _normalize_pc(gen_dev)

    # Canonical X-axis (axis=0) NSCD (overall + per-k breakdown)
    nscd_gen_parts, nscd_gt_parts = [], []
    for i in range(0, n_eval, 32):
        j = min(i + 32, n_eval)
        _, _, ns_g = compute_nscd(gen_dev[i:j], axis=0, per_sample=True)
        _, _, ns_r = compute_nscd(gt[i:j], axis=0, per_sample=True)
        nscd_gen_parts.append(ns_g)
        nscd_gt_parts.append(ns_r)
    nscd_gen = torch.cat(nscd_gen_parts, dim=0)
    nscd_gt = torch.cat(nscd_gt_parts, dim=0)

    nscd_by_k = {}
    k_arr = np.array(oracle_k_all[:n_eval])
    ns_np = nscd_gen.detach().cpu().numpy() * 1e4
    for k_val in sorted(set(oracle_k_all[:n_eval])):
        sub = ns_np[k_arr == k_val]
        nscd_by_k[str(k_val)] = {
            "count": int(sub.size),
            "nscd_x1e4_mean": float(np.mean(sub)),
            "nscd_x1e4_median": float(np.median(sub)),
        }

    metrics_list = ["cd", "emd"] if not args.no_emd else ["cd"]
    adv = compute_all_metrics(
        gen_dev,
        gt,
        batch_size=32,
        metrics_list=metrics_list,
        emd_max_points=512,
    )

    payload = {
        "ckpt": str(ckpt_path),
        "run_name": run_dir.name,
        "seed": seed,
        "seam_mode": seam_mode,
        "num_samples": n_eval,
        "infer_time_s": infer_time_s,
        "infer_ms_per_shape": (infer_time_s * 1000.0 / n_eval) if infer_time_s is not None else None,
        "test_k_distribution": {str(k): int(v) for k, v in sorted(k_hist.items())},
        "metrics": {
            "1-NNA-CD": float(adv["1-NNA-CD"]),
            "1-NNA-EMD": float(adv["1-NNA-EMD"]) if "1-NNA-EMD" in adv else None,
            "COV-CD": float(adv["COV-CD"]),
            "COV-EMD": float(adv["COV-EMD"]) if "COV-EMD" in adv else None,
            "MMD-CD": float(adv["MMD-CD"]),
            "MMD-EMD": float(adv["MMD-EMD"]) if "MMD-EMD" in adv else None,
            "nscd_axis0_gen_mean_x1e4": float(nscd_gen.mean().item() * 1e4),
            "nscd_axis0_gen_std_x1e4": float(nscd_gen.std().item() * 1e4),
            "nscd_axis0_gen_median_x1e4": float(np.median(ns_np)),
            "nscd_axis0_gt_mean_x1e4": float(nscd_gt.mean().item() * 1e4),
            "nscd_axis0_by_k": nscd_by_k,
        },
    }

    out_json = out_dir / f"{tag}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 78)
    print(f"ORACLE-PLANE RESULT — {run_dir.name} (seam={seam_mode}, N={n_eval})")
    print("=" * 78)
    print(f"  1-NNA CD  (%)  : {adv['1-NNA-CD']*100:.2f}%")
    if "1-NNA-EMD" in adv:
        print(f"  1-NNA EMD (%)  : {adv['1-NNA-EMD']*100:.2f}%")
    print(f"  COV CD    (%)  : {adv['COV-CD']*100:.2f}%")
    if "COV-EMD" in adv:
        print(f"  COV EMD   (%)  : {adv['COV-EMD']*100:.2f}%")
    print(f"  MMD CD  (x1e2) : {adv['MMD-CD']*100:.3f}")
    if "MMD-EMD" in adv:
        print(f"  MMD EMD (x1e2) : {adv['MMD-EMD']*100:.3f}")
    print(f"  NSCD (X, x1e4) : {payload['metrics']['nscd_axis0_gen_mean_x1e4']:.2f} "
          f"(med {payload['metrics']['nscd_axis0_gen_median_x1e4']:.2f}) | GT={payload['metrics']['nscd_axis0_gt_mean_x1e4']:.2f}")
    print(f"  NSCD by k      : {nscd_by_k}")
    print(f"Saved JSON -> {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Oracle-plane evaluation for Joint Orthogonal / Dihedral DiT.")
    parser.add_argument("--ckpt", type=str, required=True, help="Checkpoint .pt or run directory.")
    parser.add_argument("--cfg", type=str, default=None, help="Optional YAML config override.")
    parser.add_argument("--data_root", type=str, default=None, help="Override ShapeNetCore root_dir.")
    parser.add_argument("--symmetry_cache", type=str, default=None, help="Override symmetry cache .pt path.")
    parser.add_argument(
        "--seam_mode",
        type=str,
        default="fps",
        choices=["default", "raw", "clip", "fps", "clip_fps"],
        help="Seam mode; default 'fps' enforces exact training crop length (1.0x buffer, no clip).",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_samples", type=int, default=None, help="Optional subset size (default: all 843 test shapes).")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out_dir", type=str, default="results_review_v2/exp_d_oracle_multiplane")
    parser.add_argument("--force_resample", action="store_true")
    parser.add_argument("--no_emd", action="store_true")
    args = parser.parse_args()
    run_oracle_eval(args)


if __name__ == "__main__":
    main()
