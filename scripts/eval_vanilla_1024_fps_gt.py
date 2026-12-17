#!/usr/bin/env python3
"""
eval_vanilla_1024_fps_gt.py — Fair matched-cardinality evaluation of Vanilla DiT (1024)
against ShapeNet Table Ground Truth subsampled to 1024 points via Farthest Point Sampling (FPS).

Addresses Review v2 §1.2:
  - Evaluates cached 1024-point generated samples (K=3 seeds) against 2048-point test GT
    subsampled to 1024 points via FPS (matching cardinality for 1-NNA / COV / MMD and NSCD).
  - Reports Ground Truth NSCD at 1024 points (and 2048 points) including mean, std, median, and IQR.
  - Zero re-sampling required (loads existing cached_samples/*.pt).

Usage (from inside sym-noise-3d/):
    python scripts/eval_vanilla_1024_fps_gt.py \
        --run_dirs runs_final_big/pointtransformer_dit_baseline_1024_big_s0_* \
                   runs_final_big/pointtransformer_dit_baseline_1024_big_s1_* \
                   runs_final_big/pointtransformer_dit_baseline_1024_big_s2_* \
        --data_root /data/rtapiag/ShapeNetCore \
        --out_dir results_review_v2/exp_a_vanilla_1024_fps_gt
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import statistics
import sys
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import ShapeNetDataset
from src.metrics import compute_all_metrics, compute_nscd
from src.utils.common import get_device, load_cfg, set_seed
from src.utils.symmetry_planes import farthest_point_sample


def _normalize_pc(pc: torch.Tensor) -> torch.Tensor:
    """Identical shape normalization used in src/eval.py (zero-center, unit max radius)."""
    centroid = pc.mean(dim=1, keepdim=True)
    pc = pc - centroid
    dist = torch.sqrt((pc ** 2).sum(dim=2, keepdim=True)).max(dim=1, keepdim=True)[0]
    dist[dist < 1e-8] = 1.0
    return pc / dist


def _dist_stats(vals_1d: torch.Tensor, scale: float = 1e4) -> dict[str, float]:
    arr = vals_1d.detach().cpu().float().numpy() * scale
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def _find_cached_samples(run_dir: pathlib.Path) -> pathlib.Path:
    cache_dir = run_dir / "cached_samples"
    cands = sorted(cache_dir.glob("best_n*_evalall.pt"))
    if not cands:
        cands = sorted(cache_dir.glob("*.pt"))
    if not cands:
        raise FileNotFoundError(f"No cached samples found in {cache_dir}")
    return cands[0]


def _load_run_cfg(run_dir: pathlib.Path) -> dict[str, Any]:
    cfg_yaml = run_dir / "config.yaml"
    if cfg_yaml.exists():
        return load_cfg(str(cfg_yaml))
    hist_path = run_dir / "training_history.json"
    if hist_path.exists():
        with open(hist_path, "r", encoding="utf-8") as f:
            hist = json.load(f)
        if isinstance(hist, dict) and isinstance(hist.get("config"), dict):
            return hist["config"]
    raise FileNotFoundError(f"Could not locate config.yaml or training_history.json in {run_dir}")


def _resolve_data_root(cfg: dict[str, Any], override: str | None) -> str:
    if override and pathlib.Path(override).exists():
        return override
    cfg_root = str(cfg.get("data", {}).get("root_dir", "data/ShapeNetCore"))
    for cand in [cfg_root, "data/ShapeNetCore", "../data/ShapeNetCore", "/data/rtapiag/ShapeNetCore"]:
        if pathlib.Path(cand).exists():
            return cand
    raise FileNotFoundError(f"ShapeNetCore data_root not found (tried override={override}, cfg={cfg_root}).")


@torch.no_grad()
def eval_single_seed(
    run_dir: pathlib.Path,
    data_root_override: str | None,
    device: torch.device,
    gt_source_points: int,
    target_points: int,
    compute_emd: bool,
    emd_max_points: int,
    batch_size: int,
    sym_axis: int,
) -> dict[str, Any]:
    cfg = _load_run_cfg(run_dir)
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    cache_path = _find_cached_samples(run_dir)
    samples = torch.load(cache_path, map_location="cpu", weights_only=True)
    if samples.ndim != 3 or samples.shape[-1] != 3:
        raise ValueError(f"Unexpected cached samples shape {tuple(samples.shape)} in {cache_path}")
    if samples.shape[1] != target_points:
        raise ValueError(f"Expected {target_points}-pt samples in {cache_path}, got {samples.shape[1]}")

    data_root = _resolve_data_root(cfg, data_root_override)
    data_cfg = cfg.get("data", {})
    splits_path = run_dir / "splits.json"
    if not splits_path.exists():
        raise FileNotFoundError(f"Missing splits.json in {run_dir}")
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    test_indices = splits["test"]

    print(f"\n[exp_a] Run: {run_dir.name} | seed={seed} | n_test={len(test_indices)}")
    print(f"[exp_a]   Cached samples: {cache_path} shape={tuple(samples.shape)}")
    print(f"[exp_a]   Loading {gt_source_points}-pt GT from {data_root} and FPS-subsampling to {target_points} pts...")

    full_ds = ShapeNetDataset(
        root_dir=data_root,
        num_points=gt_source_points,
        max_models=None,
        categories=data_cfg.get("categories", ["table"]),
        augment=False,
    )
    ds = Subset(full_ds, test_indices)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4, drop_last=False)

    gt_2048_list = []
    for batch in loader:
        pts = batch["points"] if isinstance(batch, dict) else batch
        gt_2048_list.append(pts)
    gt_2048 = torch.cat(gt_2048_list, dim=0)

    n_eval = min(int(samples.shape[0]), int(gt_2048.shape[0]))
    gen_1024 = samples[:n_eval].to(device=device, dtype=torch.float32)
    gt_2048 = gt_2048[:n_eval].to(device=device, dtype=torch.float32)

    # FPS subsample GT from 2048 -> 1024 in batches on GPU
    gt_1024_parts = []
    for i in range(0, n_eval, 32):
        j = min(i + 32, n_eval)
        gt_1024_parts.append(farthest_point_sample(gt_2048[i:j], target_points))
    gt_1024_fps = torch.cat(gt_1024_parts, dim=0)

    # Normalize exactly as src/eval.py
    gen_1024 = _normalize_pc(gen_1024)
    gt_1024_fps = _normalize_pc(gt_1024_fps)
    gt_2048_norm = _normalize_pc(gt_2048)

    # Compute NSCD / Sym-CD for gen (1024), GT (1024 FPS), and GT (2048)
    nscd_gen_parts, sym_gen_parts = [], []
    nscd_gt1024_parts, sym_gt1024_parts = [], []
    nscd_gt2048_parts, sym_gt2048_parts = [], []
    for i in range(0, n_eval, 32):
        j = min(i + 32, n_eval)
        cd_g, _, ns_g = compute_nscd(gen_1024[i:j], axis=sym_axis, per_sample=True)
        cd_r1, _, ns_r1 = compute_nscd(gt_1024_fps[i:j], axis=sym_axis, per_sample=True)
        cd_r2, _, ns_r2 = compute_nscd(gt_2048_norm[i:j], axis=sym_axis, per_sample=True)
        sym_gen_parts.append(cd_g)
        nscd_gen_parts.append(ns_g)
        sym_gt1024_parts.append(cd_r1)
        nscd_gt1024_parts.append(ns_r1)
        sym_gt2048_parts.append(cd_r2)
        nscd_gt2048_parts.append(ns_r2)

    nscd_gen = torch.cat(nscd_gen_parts, dim=0)
    sym_gen = torch.cat(sym_gen_parts, dim=0)
    nscd_gt1024 = torch.cat(nscd_gt1024_parts, dim=0)
    sym_gt1024 = torch.cat(sym_gt1024_parts, dim=0)
    nscd_gt2048 = torch.cat(nscd_gt2048_parts, dim=0)
    sym_gt2048 = torch.cat(sym_gt2048_parts, dim=0)

    metrics_list = ["cd", "emd"] if compute_emd else ["cd"]
    adv = compute_all_metrics(
        gen_1024,
        gt_1024_fps,
        batch_size=batch_size,
        metrics_list=metrics_list,
        emd_max_points=emd_max_points,
    )

    gen_nscd_stats = _dist_stats(nscd_gen, scale=1e4)
    gt1024_nscd_stats = _dist_stats(nscd_gt1024, scale=1e4)
    gt2048_nscd_stats = _dist_stats(nscd_gt2048, scale=1e4)

    result = {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "cached_samples": str(cache_path),
        "seed": seed,
        "num_samples": n_eval,
        "gen_num_points": target_points,
        "gt_num_points": target_points,
        "gt_subsample_method": f"fps_from_{gt_source_points}",
        "emd_max_points": emd_max_points,
        "sym_axis": sym_axis,
        "metrics": {
            "1-NNA-CD": float(adv["1-NNA-CD"]),
            "1-NNA-EMD": float(adv["1-NNA-EMD"]) if "1-NNA-EMD" in adv else None,
            "COV-CD": float(adv["COV-CD"]),
            "COV-EMD": float(adv["COV-EMD"]) if "COV-EMD" in adv else None,
            "MMD-CD": float(adv["MMD-CD"]),
            "MMD-EMD": float(adv["MMD-EMD"]) if "MMD-EMD" in adv else None,
            "nscd_gen_mean": float(nscd_gen.mean().item()),
            "nscd_gen_std": float(nscd_gen.std().item()),
            "nscd_gt_1024_mean": float(nscd_gt1024.mean().item()),
            "nscd_gt_1024_std": float(nscd_gt1024.std().item()),
            "nscd_gt_2048_mean": float(nscd_gt2048.mean().item()),
            "nscd_gt_2048_std": float(nscd_gt2048.std().item()),
            "nscd_gen_x1e4_stats": gen_nscd_stats,
            "nscd_gt_1024_x1e4_stats": gt1024_nscd_stats,
            "nscd_gt_2048_x1e4_stats": gt2048_nscd_stats,
            "sym_cd_gen_mean": float(sym_gen.mean().item()),
            "sym_cd_gt_1024_mean": float(sym_gt1024.mean().item()),
            "sym_cd_gt_2048_mean": float(sym_gt2048.mean().item()),
        },
    }

    print(
        f"[exp_a]   1-NNA CD={adv['1-NNA-CD']*100:.2f}% | "
        f"EMD={(adv.get('1-NNA-EMD', float('nan'))*100):.2f}% | "
        f"COV CD={adv['COV-CD']*100:.2f}% | "
        f"MMD CD={adv['MMD-CD']*100:.3f}e-2"
    )
    print(
        f"[exp_a]   NSCD (x1e4): Gen={gen_nscd_stats['mean']:.2f} (med {gen_nscd_stats['median']:.2f}) | "
        f"GT-1024-FPS={gt1024_nscd_stats['mean']:.2f} (med {gt1024_nscd_stats['median']:.2f}) | "
        f"GT-2048={gt2048_nscd_stats['mean']:.2f} (med {gt2048_nscd_stats['median']:.2f})"
    )
    return result


def _agg(vals: list[float]) -> dict[str, float]:
    return {
        "mean": float(statistics.mean(vals)),
        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair 1024-vs-1024 FPS GT evaluation for Vanilla DiT (1024).")
    parser.add_argument(
        "--run_dirs",
        nargs="+",
        required=True,
        help="Run directories (or globs) for pointtransformer_dit_baseline_1024_big_s*.",
    )
    parser.add_argument("--data_root", type=str, default=None, help="Override ShapeNetCore root_dir.")
    parser.add_argument("--out_dir", type=str, default="results_review_v2/exp_a_vanilla_1024_fps_gt")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--gt_source_points", type=int, default=2048)
    parser.add_argument("--target_points", type=int, default=1024)
    parser.add_argument("--emd_max_points", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--sym_axis", type=int, default=0)
    parser.add_argument("--no_emd", action="store_true", help="Skip EMD metrics (faster debug).")
    args = parser.parse_args()

    resolved_dirs: list[pathlib.Path] = []
    for pattern in args.run_dirs:
        matches = sorted(glob.glob(pattern))
        if matches:
            for m in matches:
                p = pathlib.Path(m)
                if p.is_dir():
                    resolved_dirs.append(p)
        else:
            p = pathlib.Path(pattern)
            if p.is_dir():
                resolved_dirs.append(p)
    if not resolved_dirs:
        raise FileNotFoundError(f"No valid run directories matched: {args.run_dirs}")

    device = get_device(args.device)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed = []
    for rdir in resolved_dirs:
        res = eval_single_seed(
            run_dir=rdir,
            data_root_override=args.data_root,
            device=device,
            gt_source_points=args.gt_source_points,
            target_points=args.target_points,
            compute_emd=not args.no_emd,
            emd_max_points=args.emd_max_points,
            batch_size=args.batch_size,
            sym_axis=args.sym_axis,
        )
        per_seed.append(res)
        seed_json = out_dir / f"{rdir.name}_gt1024_fps.json"
        with open(seed_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    # Aggregate across K seeds
    summary = {
        "K": len(per_seed),
        "gen_num_points": args.target_points,
        "gt_num_points": args.target_points,
        "gt_subsample_method": f"fps_from_{args.gt_source_points}",
        "emd_max_points": args.emd_max_points,
        "1-NNA-CD_pct": _agg([r["metrics"]["1-NNA-CD"] * 100.0 for r in per_seed]),
        "COV-CD_pct": _agg([r["metrics"]["COV-CD"] * 100.0 for r in per_seed]),
        "MMD-CD_x1e2": _agg([r["metrics"]["MMD-CD"] * 100.0 for r in per_seed]),
        "NSCD_gen_x1e4": _agg([r["metrics"]["nscd_gen_mean"] * 1e4 for r in per_seed]),
        "NSCD_gen_median_x1e4": _agg([r["metrics"]["nscd_gen_x1e4_stats"]["median"] for r in per_seed]),
        "NSCD_gt_1024_fps_x1e4": _agg([r["metrics"]["nscd_gt_1024_mean"] * 1e4 for r in per_seed]),
        "NSCD_gt_1024_fps_median_x1e4": _agg([r["metrics"]["nscd_gt_1024_x1e4_stats"]["median"] for r in per_seed]),
        "NSCD_gt_2048_x1e4": _agg([r["metrics"]["nscd_gt_2048_mean"] * 1e4 for r in per_seed]),
        "NSCD_gt_2048_median_x1e4": _agg([r["metrics"]["nscd_gt_2048_x1e4_stats"]["median"] for r in per_seed]),
        "per_seed": per_seed,
    }
    if not args.no_emd:
        summary["1-NNA-EMD_pct"] = _agg([r["metrics"]["1-NNA-EMD"] * 100.0 for r in per_seed])
        summary["COV-EMD_pct"] = _agg([r["metrics"]["COV-EMD"] * 100.0 for r in per_seed])
        summary["MMD-EMD_x1e2"] = _agg([r["metrics"]["MMD-EMD"] * 100.0 for r in per_seed])

    summary_path = out_dir / "summary_vanilla_1024_fps_gt.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 78)
    print(f"SUMMARY — Vanilla DiT (1024) vs GT-1024-FPS (K={len(per_seed)})")
    print("=" * 78)
    print(f"  1-NNA CD  (%)  : {summary['1-NNA-CD_pct']['mean']:.2f} +/- {summary['1-NNA-CD_pct']['std']:.2f}")
    if "1-NNA-EMD_pct" in summary:
        print(f"  1-NNA EMD (%)  : {summary['1-NNA-EMD_pct']['mean']:.2f} +/- {summary['1-NNA-EMD_pct']['std']:.2f}")
    print(f"  COV CD    (%)  : {summary['COV-CD_pct']['mean']:.2f} +/- {summary['COV-CD_pct']['std']:.2f}")
    if "COV-EMD_pct" in summary:
        print(f"  COV EMD   (%)  : {summary['COV-EMD_pct']['mean']:.2f} +/- {summary['COV-EMD_pct']['std']:.2f}")
    print(f"  MMD CD  (x1e2) : {summary['MMD-CD_x1e2']['mean']:.3f} +/- {summary['MMD-CD_x1e2']['std']:.3f}")
    if "MMD-EMD_x1e2" in summary:
        print(f"  MMD EMD (x1e2) : {summary['MMD-EMD_x1e2']['mean']:.3f} +/- {summary['MMD-EMD_x1e2']['std']:.3f}")
    print(f"  NSCD Gen (x1e4): {summary['NSCD_gen_x1e4']['mean']:.2f} +/- {summary['NSCD_gen_x1e4']['std']:.2f} (med {summary['NSCD_gen_median_x1e4']['mean']:.2f})")
    print(f"  NSCD GT-1024   : {summary['NSCD_gt_1024_fps_x1e4']['mean']:.2f} +/- {summary['NSCD_gt_1024_fps_x1e4']['std']:.2f} (med {summary['NSCD_gt_1024_fps_median_x1e4']['mean']:.2f})")
    print(f"  NSCD GT-2048   : {summary['NSCD_gt_2048_x1e4']['mean']:.2f} +/- {summary['NSCD_gt_2048_x1e4']['std']:.2f} (med {summary['NSCD_gt_2048_median_x1e4']['mean']:.2f})")
    print(f"Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
