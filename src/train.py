from __future__ import annotations

import argparse as ap
import json
import math
import os
import pathlib
import time
from contextlib import nullcontext
from datetime import datetime
from typing import Optional

import torch
from torch.utils.data import DataLoader

from src.data import build_datasets_from_config
from src.losses import (
    build_joint_symmetry_plane_loss,
    build_loss,
    build_sym_learned_plane_loss,
    build_true_joint_symmetry_plane_loss,
)
from src.metrics.metrics import chamfer_distance, earth_movers_distance
from src.models import (
    LionAutoencoder,
    LionTwoPriorsDDM,
    PointAutoencoder,
    PointTransformerTrueJointDiT,
    PointTransformerTrueJointMultiplaneDiT,
    PointTransformerTrueJointMultiplaneRelativeDiT,
    PointTransformerTrueJointMultiplaneDihedralDiT,
    PointTransformerTrueJointMultiplaneSparseDiT,
    PTJointSymPlane,
    PTSymLearnedPlane,
    PVCNNJointSymPlane,
    PVCNNSymLearnedPlane,
    PVCNNTrueJoint,
    build_model,
)
from src.schedulers import build_beta_schedule, build_noise_type
from src.schedulers.forward import ForwardDiffusion
from src.utils.checkpoint import load_ckpt_config, save_ckpt, save_training_history
from src.utils.common import (
    get_device,
    get_run_id,
    load_cfg,
    resolve_dated_root,
    set_seed,
)
from src.utils.ema import build_ema_model
from src.utils.joint_modes import (
    get_joint_mode_config,
    get_selection_reference_mode,
    infer_plane_mode_enabled,
    resolve_plane_target,
    select_training_plane,
    validate_joint_configuration,
)
from src.utils.lr import build_optimizer_and_scheduler
from src.utils.symmetry_planes import (
    gather_points,
    normalize_plane,
    reflect_points,
    zero_inactive_planes,
)


def unpack_batch(batch, device: torch.device):
    if isinstance(batch, dict):
        x0 = batch["points"].to(device)
        plane0 = batch.get("symmetry_plane")
        if plane0 is not None:
            plane0 = plane0.to(device)
        return x0, plane0
    return batch.to(device), None


def _format_plane(plane: torch.Tensor) -> str:
    values = [float(v) for v in plane.detach().cpu().tolist()]
    return "[{:.4f}, {:.4f}, {:.4f}, {:.4f}]".format(*values)


def _prepare_debug_batch(
    ds, device: torch.device, batch_size: int
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    if ds is None:
        return None
    items = []
    for idx in range(min(int(batch_size), len(ds))):
        item = ds[idx]
        if not isinstance(item, dict):
            return None
        if "points" not in item or "symmetry_plane" not in item:
            return None
        items.append(item)
    if not items:
        return None
    x0 = torch.stack([item["points"] for item in items], dim=0).to(device)
    plane0 = torch.stack([item["symmetry_plane"] for item in items], dim=0).to(device)
    return x0, plane0


def _joint_debug_cfg(cfg: dict) -> dict:
    debug_cfg = cfg.get("debug", {}) or {}
    plane_cfg = (
        debug_cfg.get("conditional_plane_monitor", {})
        or debug_cfg.get("joint_plane_monitor", {})
        or {}
    )
    return {
        "enabled": bool(plane_cfg.get("enabled", False)),
        "source": str(plane_cfg.get("source", "val")).lower(),
        "batch_size": int(plane_cfg.get("batch_size", 4)),
        "timesteps": plane_cfg.get("timesteps", plane_cfg.get("timestep", "mid")),
        "metric": str(plane_cfg.get("metric", "cd")).lower(),
        "print_every": int(plane_cfg.get("print_every", 1)),
    }


def _resolve_debug_timestep(spec, T: int) -> int:
    if isinstance(spec, str):
        s = spec.lower()
        if s == "mid":
            return max(0, min(T - 1, T // 2))
        if s == "low":
            return max(0, min(T - 1, T // 10))
        if s == "high":
            return max(0, min(T - 1, (9 * T) // 10))
        return max(0, min(T - 1, int(s)))
    return max(0, min(T - 1, int(spec)))


def _resolve_debug_timesteps(spec, T: int) -> list[int]:
    if isinstance(spec, (list, tuple)):
        raw = [_resolve_debug_timestep(item, T) for item in spec]
    else:
        raw = [_resolve_debug_timestep(spec, T)]
    seen: set[int] = set()
    out: list[int] = []
    for item in raw:
        if item not in seen:
            seen.add(item)
            out.append(item)
    if not out:
        out.append(max(0, min(T - 1, T // 2)))
    return out


def _batch_jaccard(
    indices_a: torch.Tensor, indices_b: torch.Tensor, num_points: int
) -> torch.Tensor:
    mask_a = torch.zeros(
        indices_a.shape[0], num_points, dtype=torch.bool, device=indices_a.device
    )
    mask_b = torch.zeros(
        indices_b.shape[0], num_points, dtype=torch.bool, device=indices_b.device
    )
    mask_a.scatter_(1, indices_a, True)
    mask_b.scatter_(1, indices_b, True)
    intersection = (mask_a & mask_b).sum(dim=1).float()
    union = (mask_a | mask_b).sum(dim=1).float().clamp(min=1.0)
    return intersection / union


def _build_noisy_state(
    x0: torch.Tensor,
    plane0: torch.Tensor,
    eps_points: torch.Tensor,
    eps_plane: torch.Tensor,
    alpha_bar_t: torch.Tensor,
):
    sqrt_ab_points = torch.sqrt(alpha_bar_t).view(1, 1, 1)
    sqrt_1m_points = torch.sqrt((1.0 - alpha_bar_t).clamp(min=1e-8)).view(1, 1, 1)
    x_t = (sqrt_ab_points * x0) + (sqrt_1m_points * eps_points)
    sqrt_ab_plane = torch.sqrt(alpha_bar_t).view(1, 1)
    sqrt_1m_plane = torch.sqrt((1.0 - alpha_bar_t).clamp(min=1e-8)).view(1, 1)
    plane_t = (sqrt_ab_plane * plane0) + (sqrt_1m_plane * eps_plane)
    return x_t, plane_t


def run_joint_plane_debug_snapshot(
    model: torch.nn.Module,
    forward: ForwardDiffusion,
    alpha_bars: torch.Tensor,
    debug_batch: Optional[tuple[torch.Tensor, torch.Tensor]],
    cfg: dict,
    *,
    timesteps: list[int],
    recon_metric: str,
    global_step: int,
    epoch: int,
) -> Optional[dict[str, float | int | list[float]]]:
    if debug_batch is None:
        return None
    x0, plane0 = debug_batch
    batch_size, num_points, _ = x0.shape
    eps_points = torch.randn_like(x0)
    eps_plane = torch.randn_like(plane0)
    step_metrics: list[dict[str, float | int]] = []
    first_plane_pred_0: torch.Tensor | None = None

    with torch.no_grad():
        for timestep in timesteps:
            t = torch.full(
                (batch_size,), int(timestep), dtype=torch.long, device=x0.device
            )
            alpha_t = alpha_bars[t]
            x_t, plane_t = _build_noisy_state(
                x0, plane0, eps_points, eps_plane, alpha_t[0]
            )
            result = model(x_t, plane_t, t, alpha_t, selection_plane=None)
            plane_pred = normalize_plane(result["plane_x0_pred"])
            if first_plane_pred_0 is None:
                first_plane_pred_0 = plane_pred[0].detach().clone()
            active_plane = normalize_plane(result.get("selection_plane", plane_pred))

            cos = torch.nn.functional.cosine_similarity(
                plane_pred[:, :3], plane0[:, :3], dim=-1
            ).clamp(min=-1.0, max=1.0)
            angle_deg = torch.rad2deg(torch.acos(cos))
            offset_abs = (plane_pred[:, 3] - plane0[:, 3]).abs()

            n = active_plane[:, :3]
            d = active_plane[:, 3:4]
            dist = torch.bmm(x_t, n.unsqueeze(2)).squeeze(2) - d
            positive = (dist >= 0).sum(dim=1).float()
            negative = (dist < 0).sum(dim=1).float()
            side_imbalance = ((positive - negative).abs() / float(num_points)).mean()

            indices = result["indices"]
            eps_half = result["eps_pred_half"]
            selection_method = str(result.get("selection_method", "hard")).lower()
            if selection_method == "soft":
                x_half = result.get("x_selected")
                if x_half is None:
                    x_half = gather_points(x_t, indices)
            else:
                x_half = gather_points(x_t, indices)
            abar = alpha_t.view(batch_size, 1, 1)
            x0_half = (
                x_half - torch.sqrt((1.0 - abar).clamp(min=1e-8)) * eps_half
            ) / torch.sqrt(abar.clamp(min=1e-8))
            if get_joint_mode_config(cfg).geometry_mode == "full":
                x0_reconstructed = x0_half
            else:
                x0_reflected = reflect_points(x0_half, plane_pred)
                x0_reconstructed = torch.cat([x0_half, x0_reflected], dim=1)

            if recon_metric == "emd":
                recon = earth_movers_distance(x0_reconstructed, x0).mean()
            else:
                recon = chamfer_distance(x0_reconstructed, x0).mean()
            recon = torch.nan_to_num(recon, nan=0.0, posinf=0.0, neginf=0.0)

            jaccard_mean = float("nan")
            if timestep > 0:
                t_prev = torch.full(
                    (batch_size,), int(timestep - 1), dtype=torch.long, device=x0.device
                )
                alpha_prev = alpha_bars[t_prev]
                x_prev, plane_prev = _build_noisy_state(
                    x0, plane0, eps_points, eps_plane, alpha_prev[0]
                )
                result_prev = model(
                    x_prev, plane_prev, t_prev, alpha_prev, selection_plane=None
                )
                jaccard = _batch_jaccard(indices, result_prev["indices"], num_points)
                jaccard_mean = float(jaccard.mean().item())

            step_metrics.append(
                {
                    "timestep": int(timestep),
                    "mean_cos": float(cos.mean().item()),
                    "mean_angle_deg": float(angle_deg.mean().item()),
                    "mean_abs_offset": float(offset_abs.mean().item()),
                    "mean_side_imbalance": float(side_imbalance.item()),
                    "mean_recon": float(recon.item()),
                    "mean_jaccard_t_to_t_minus_1": float(jaccard_mean),
                }
            )

    if not step_metrics:
        return None

    mean_cos = sum(float(item["mean_cos"]) for item in step_metrics) / len(step_metrics)
    mean_abs_offset = sum(
        float(item["mean_abs_offset"]) for item in step_metrics
    ) / len(step_metrics)
    mean_angle_deg = sum(float(item["mean_angle_deg"]) for item in step_metrics) / len(
        step_metrics
    )
    mean_side_imbalance = sum(
        float(item["mean_side_imbalance"]) for item in step_metrics
    ) / len(step_metrics)
    mean_recon = sum(float(item["mean_recon"]) for item in step_metrics) / len(
        step_metrics
    )

    valid_jaccard = [
        float(item["mean_jaccard_t_to_t_minus_1"])
        for item in step_metrics
        if not math.isnan(float(item["mean_jaccard_t_to_t_minus_1"]))
    ]
    mean_jaccard = (
        float(sum(valid_jaccard) / len(valid_jaccard))
        if valid_jaccard
        else float("nan")
    )

    metrics = {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "timesteps": [int(t) for t in timesteps],
        "mean_cos": float(mean_cos),
        "mean_angle_deg": float(mean_angle_deg),
        "mean_abs_offset": float(mean_abs_offset),
        "mean_side_imbalance": float(mean_side_imbalance),
        "mean_recon": float(mean_recon),
        "mean_jaccard_t_to_t_minus_1": float(mean_jaccard),
        "gt_plane_0": [float(v) for v in plane0[0].detach().cpu().tolist()],
        "pred_plane_0": [
            float(v)
            for v in (
                first_plane_pred_0 if first_plane_pred_0 is not None else plane0[0]
            )
            .detach()
            .cpu()
            .tolist()
        ],
        "steps": step_metrics,
    }
    print(
        f"[joint-plane-debug] epoch={epoch} step={global_step} | timesteps={metrics['timesteps']}"
    )
    print(
        f"[joint-plane-debug] mean_cos={metrics['mean_cos']:.6f} | mean_angle_deg={metrics['mean_angle_deg']:.6f} "
        f"| mean_abs_offset={metrics['mean_abs_offset']:.6f} | mean_side_imbalance={metrics['mean_side_imbalance']:.6f} "
        f"| mean_recon={metrics['mean_recon']:.6f} | mean_jaccard={metrics['mean_jaccard_t_to_t_minus_1']:.6f}"
    )
    for item in step_metrics:
        print(
            f"[joint-plane-debug] t={int(item['timestep'])} | cos={float(item['mean_cos']):.6f} "
            f"| angle_deg={float(item['mean_angle_deg']):.6f} | abs_offset={float(item['mean_abs_offset']):.6f} "
            f"| side_imbalance={float(item['mean_side_imbalance']):.6f} | recon={float(item['mean_recon']):.6f} "
            f"| jaccard_prev={float(item['mean_jaccard_t_to_t_minus_1']):.6f}"
        )
    print(f"[joint-plane-debug] gt_plane_0={_format_plane(plane0[0])}")
    if first_plane_pred_0 is not None:
        print(f"[joint-plane-debug] pred_plane_0={_format_plane(first_plane_pred_0)}")
    return metrics


def load_autoencoder(cfg, device, ae_ckpt: str | None = None):
    ae_cfg = cfg.get("autoencoder", {})

    if not ae_ckpt:
        raise ValueError(
            "Autoencoder checkpoint not specified. "
            "Pass --ae_ckpt to src.train or set AE_CHECKPOINT in the environment."
        )

    p = pathlib.Path(ae_ckpt)
    if p.is_dir():
        if (p / "best.pt").exists():
            ae_ckpt = str(p / "best.pt")
            print(f"[train] AE checkpoint directory provided, using best.pt: {ae_ckpt}")
        elif (p / "last.pt").exists():
            ae_ckpt = str(p / "last.pt")
            print(f"[train] AE checkpoint directory provided, using last.pt: {ae_ckpt}")

    ae_type = str(ae_cfg.get("type", "point_mlp")).lower()
    num_points = int(cfg["train"]["num_points"])

    ckpt_cfg = load_ckpt_config(ae_ckpt)
    if ckpt_cfg is not None:
        ckpt_train = ckpt_cfg.get("train", {})
        ckpt_ae = ckpt_cfg.get("autoencoder", {})
        ckpt_num_points = ckpt_train.get("num_points", None)
        if ckpt_num_points is not None and int(ckpt_num_points) != num_points:
            raise ValueError(
                f"AE num_points mismatch: ckpt={ckpt_num_points} cfg={num_points}. "
                "Use the same num_points for AE and priors."
            )
        if ae_type in {"lion", "lion_pvcnn"}:
            ckpt_g = ckpt_ae.get("global_latent_dim", None)
            ckpt_l = ckpt_ae.get("local_latent_dim", None)
            if ckpt_g is not None and int(ckpt_g) != int(
                ae_cfg.get("global_latent_dim", 128)
            ):
                raise ValueError(
                    f"AE global_latent_dim mismatch: ckpt={ckpt_g} cfg={ae_cfg.get('global_latent_dim', 128)}."
                )
            if ckpt_l is not None and int(ckpt_l) != int(
                ae_cfg.get("local_latent_dim", 16)
            ):
                raise ValueError(
                    f"AE local_latent_dim mismatch: ckpt={ckpt_l} cfg={ae_cfg.get('local_latent_dim', 16)}."
                )

    if ae_type in {"lion", "lion_pvcnn"}:
        global_latent_dim = int(ae_cfg.get("global_latent_dim", 128))
        local_latent_dim = int(ae_cfg.get("local_latent_dim", 16))
        log_sigma_clip = None
        if "log_sigma_clip" in ae_cfg and ae_cfg["log_sigma_clip"] is not None:
            clip_cfg = ae_cfg["log_sigma_clip"]
            if isinstance(clip_cfg, (list, tuple)) and len(clip_cfg) == 2:
                log_sigma_clip = (float(clip_cfg[0]), float(clip_cfg[1]))
            elif isinstance(clip_cfg, dict):
                log_sigma_clip = (
                    float(clip_cfg.get("min", -10.0)),
                    float(clip_cfg.get("max", 2.0)),
                )
        ae = LionAutoencoder(
            num_points=num_points,
            input_dim=int(cfg.get("model", {}).get("input_dim", 3)),
            global_latent_dim=global_latent_dim,
            local_latent_dim=local_latent_dim,
            hidden_dim=int(ae_cfg.get("hidden_dim", 128)),
            resolution=int(ae_cfg.get("resolution", 32)),
            enc_blocks=int(ae_cfg.get("enc_blocks", 3)),
            local_enc_blocks=int(ae_cfg.get("local_enc_blocks", 2)),
            dec_blocks=int(ae_cfg.get("dec_blocks", 3)),
            log_sigma_clip=log_sigma_clip,
            skip_weight=float(ae_cfg.get("skip_weight", 0.01)),
            pts_sigma_offset=float(ae_cfg.get("pts_sigma_offset", 2.0)),
            hard_symmetry_enabled=bool(
                ((ae_cfg.get("symmetry", {}) or {}).get("hard", {}) or {}).get(
                    "enabled", False
                )
            ),
            symmetry_axis=int((ae_cfg.get("symmetry", {}) or {}).get("axis", 0)),
        ).to(device)
    elif ae_type == "point_mlp":
        latent_dim = int(
            ae_cfg.get("latent_dim", cfg.get("model", {}).get("latent_dim", 256))
        )
        ae_hidden_dim = int(ae_cfg.get("hidden_dim", 128))
        ae = PointAutoencoder(
            num_points=num_points, hidden_dim=ae_hidden_dim, latent_dim=latent_dim
        ).to(device)
    else:
        raise ValueError(f"Unknown autoencoder.type: {ae_type}")

    state = torch.load(ae_ckpt, map_location=device)
    if isinstance(state, dict):
        state_dict = (
            state.get("model_state_dict")
            or state.get("state_dict")
            or state.get("model")
            or state
        )
    else:
        state_dict = state
    ae.load_state_dict(state_dict, strict=True)
    ae.eval()
    for p in ae.parameters():
        p.requires_grad = False

    print(f"[train] Loaded autoencoder ({ae_type}) from {ae_ckpt}")
    return ae


def sample_timesteps(batch_size: int, T: int, device: torch.device) -> torch.Tensor:
    return torch.randint(
        low=0, high=T, size=(batch_size,), device=device, dtype=torch.long
    )


def parse_args() -> ap.Namespace:
    p = ap.ArgumentParser(description="Baseline Diffusion - Train")
    p.add_argument("--cfg", type=str, default=None, help="Path to config YAML file or directory of configs.")
    p.add_argument(
        "--ae_ckpt",
        type=str,
        default=None,
        help=(
            "Autoencoder checkpoint path for latent diffusion. "
            "If omitted, AE_CHECKPOINT from the environment will be used."
        ),
    )
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a checkpoint (.pt file) or run directory to resume training.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.cfg is None and args.resume is None:
        args.cfg = "cfgs/default.yaml"

    if args.cfg is not None and pathlib.Path(args.cfg).is_dir():
        import subprocess
        import sys
        cfg_path_obj = pathlib.Path(args.cfg)
        print(f"[train] Directory provided for --cfg: {cfg_path_obj}")
        yaml_files = sorted(list(cfg_path_obj.rglob("*.yaml")) + list(cfg_path_obj.rglob("*.yml")))
        if not yaml_files:
            print(f"[train] No YAML files found in {cfg_path_obj}")
            return
        
        print(f"[train] Found {len(yaml_files)} config files to train sequentially.")
        for i, yml_file in enumerate(yaml_files, 1):
            rel_name = str(yml_file.relative_to(cfg_path_obj))
            print("\n" + "=" * 60)
            print(f"[{i}/{len(yaml_files)}] Training config: {rel_name}")
            print(f"{'='*60}")
            
            cmd = [sys.executable, "-m", "src.train", "--cfg", str(yml_file)]
            if args.ae_ckpt:
                cmd.extend(["--ae_ckpt", args.ae_ckpt])
            if args.resume:
                cmd.extend(["--resume", args.resume])
            
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                print(f"[train] ERROR: Training failed for {rel_name} with exit code {e.returncode}")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    resume_ckpt_path = None
    if args.resume:
        from src.utils.checkpoint import resolve_ckpt_path, load_ckpt_config
        resume_ckpt_path = resolve_ckpt_path(args.resume)
        ckpt_path_obj = pathlib.Path(resume_ckpt_path)
        run_dir = ckpt_path_obj.parent
        run_root = run_dir.parent
        run_name = run_dir.name

        if args.cfg is None:
            if (run_dir / "config.yaml").exists():
                cfg = load_cfg(str(run_dir / "config.yaml"))
            elif (run_dir / "training_history.json").exists():
                with open(run_dir / "training_history.json", "r", encoding="utf-8") as f:
                    th = json.load(f)
                    if "config" in th:
                        cfg = th["config"]
                    else:
                        raise ValueError(f"Could not find 'config' in {run_dir / 'training_history.json'}")
            else:
                recovered_cfg = load_ckpt_config(resume_ckpt_path)
                if recovered_cfg is not None:
                    cfg = recovered_cfg
                else:
                    raise ValueError(f"Could not find configuration in {run_dir}. Please provide --cfg.")
        else:
            cfg = load_cfg(args.cfg)
        print(f"[train] Resuming training in: {run_root / run_name}")
    else:
        cfg = load_cfg(args.cfg)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = str(cfg["exp_name"])
        run_id = get_run_id()
        run_name = f"{exp_name}_{run_id}"
        run_root = resolve_dated_root(cfg["train"]["out_dir"])

    set_seed(cfg.get("seed"))
    device = get_device(cfg.get("device", "auto"))
    print(f"[train] device = {device}")
    print(f"[train] experiment name = {run_name}")
    out_dir = run_root / run_name
    print(f"[train] output dir = {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    import yaml
    config_save_path = out_dir / "config.yaml"
    if not config_save_path.exists():
        with open(config_save_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, default_flow_style=False)

    use_latent = cfg.get("use_latent_diffusion", False)
    autoencoder = None
    latent_dim = None

    if use_latent:
        print("[train] MODE: Latent Diffusion")
        ae_ckpt = args.ae_ckpt or os.getenv("AE_CHECKPOINT", None)
        autoencoder = load_autoencoder(cfg, device, ae_ckpt=ae_ckpt)
        if hasattr(autoencoder, "latent_dim_total"):
            latent_dim = int(getattr(autoencoder, "latent_dim_total"))
        elif hasattr(autoencoder, "latent_dim"):
            latent_dim = int(getattr(autoencoder, "latent_dim"))
        else:
            raise ValueError("Autoencoder does not expose latent dimensionality")
    else:
        print("[train] MODE: Direct Point Cloud Diffusion")

    model = build_model(cfg).to(device)
    print(
        "[train] model params:", sum(p.numel() for p in model.parameters()) / 1e6, "M"
    )

    T = cfg["diffusion"]["T"]
    betas, alphas, alpha_bars = build_beta_schedule(cfg, device)
    noise_type = build_noise_type(cfg)
    forward = ForwardDiffusion(betas, alphas, alpha_bars, noise_type=noise_type)

    print(
        f"[train] diffusion: schedule={cfg['diffusion']['schedule']}, "
        f"noise_type={cfg['diffusion'].get('noise_type', 'gaussian')}, "
        f"T={T}, alpha_bar[0]={alpha_bars[0]:.6f}, "
        f"alpha_bar[T//2]={alpha_bars[T // 2]:.6f}, alpha_bar[-1]={alpha_bars[-1]:.6f}"
    )

    datasets = build_datasets_from_config(cfg)
    ds = datasets["train"]
    ds_val = datasets["val"]
    splits = datasets["indices"]

    split_path = run_root / run_name / "splits.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(splits, f)

    num_workers = int(cfg["train"].get("num_workers", 4))
    persistent_workers = bool(num_workers > 0)

    use_symmetry_classes = cfg.get("data", {}).get("use_symmetry_classes", False)

    if (
        use_symmetry_classes
        and hasattr(ds, "dataset")
        and hasattr(ds.dataset, "classes")
        and ds.dataset.classes is not None
    ):
        from src.data import HomogeneousClassBatchSampler
        from src.data.shapenet import shapenet_collate_fn

        subset_classes = [ds.dataset.classes[i] for i in ds.indices]
        batch_sampler = HomogeneousClassBatchSampler(
            classes=subset_classes,
            batch_size=cfg["train"]["batch_size"],
            shuffle=True,
            drop_last=False,
        )
        dl = DataLoader(
            ds,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=persistent_workers,
            collate_fn=shapenet_collate_fn,
        )
    else:
        from src.data.shapenet import shapenet_collate_fn

        dl = DataLoader(
            ds,
            batch_size=cfg["train"]["batch_size"],
            shuffle=True,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=persistent_workers,
            collate_fn=shapenet_collate_fn,
        )

    dl_val = None
    if ds_val is not None:
        if (
            use_symmetry_classes
            and hasattr(ds_val, "dataset")
            and hasattr(ds_val.dataset, "classes")
            and ds_val.dataset.classes is not None
        ):
            from src.data import HomogeneousClassBatchSampler
            from src.data.shapenet import shapenet_collate_fn

            subset_classes_val = [ds_val.dataset.classes[i] for i in ds_val.indices]
            batch_sampler_val = HomogeneousClassBatchSampler(
                classes=subset_classes_val,
                batch_size=cfg["train"]["batch_size"],
                shuffle=False,
                drop_last=False,
            )
            dl_val = DataLoader(
                ds_val,
                batch_sampler=batch_sampler_val,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=persistent_workers,
                collate_fn=shapenet_collate_fn,
            )
        else:
            from src.data.shapenet import shapenet_collate_fn

            dl_val = DataLoader(
                ds_val,
                batch_size=cfg["train"]["batch_size"],
                shuffle=False,
                drop_last=False,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=persistent_workers,
                collate_fn=shapenet_collate_fn,
            )

    ae_ok_types = (LionAutoencoder,)
    use_two_priors = bool(
        use_latent
        and isinstance(model, LionTwoPriorsDDM)
        and isinstance(autoencoder, ae_ok_types)
    )
    use_sym_plane = isinstance(model, (PVCNNSymLearnedPlane, PTSymLearnedPlane))
    use_joint_sym_plane = isinstance(model, (PVCNNJointSymPlane, PTJointSymPlane))
    use_true_joint_sym_plane = isinstance(
        model,
        (
            PVCNNTrueJoint,
            PointTransformerTrueJointDiT,
            PointTransformerTrueJointMultiplaneDiT,
            PointTransformerTrueJointMultiplaneRelativeDiT,
            PointTransformerTrueJointMultiplaneDihedralDiT,
            PointTransformerTrueJointMultiplaneSparseDiT,
        ),
    )
    if use_joint_sym_plane or use_true_joint_sym_plane:
        validate_joint_configuration(cfg, context="train")
    joint_debug_cfg = _joint_debug_cfg(cfg)
    debug_batch = None
    debug_history_path = run_root / run_name / "conditional_plane_debug.jsonl"
    if use_joint_sym_plane and joint_debug_cfg["enabled"]:
        if not infer_plane_mode_enabled(cfg):
            joint_debug_cfg["enabled"] = False
            print(
                "[train] Joint plane debug disabled: plane_mode='conditioning' is active"
            )
    if use_joint_sym_plane and joint_debug_cfg["enabled"]:
        debug_source = (
            ds_val if joint_debug_cfg["source"] == "val" and ds_val is not None else ds
        )
        debug_batch = _prepare_debug_batch(
            debug_source, device, joint_debug_cfg["batch_size"]
        )
        print(
            f"[train] Joint plane debug enabled: source={joint_debug_cfg['source']} "
            f"batch_size={joint_debug_cfg['batch_size']} timesteps={joint_debug_cfg['timesteps']} metric={joint_debug_cfg['metric']} "
            f"print_every={joint_debug_cfg['print_every']}"
        )

    sym_plane_loss_fn = None
    joint_sym_plane_loss_fn = None
    true_joint_sym_plane_loss_fn = None
    if use_sym_plane:
        sym_plane_loss_fn = build_sym_learned_plane_loss(cfg)
        print("[train] MODE: Symmetric Learned Plane")
    if use_joint_sym_plane:
        joint_sym_plane_loss_fn = build_joint_symmetry_plane_loss(cfg)
        print("[train] MODE: Joint Symmetric Plane Diffusion")
    if use_true_joint_sym_plane:
        true_joint_sym_plane_loss_fn = build_true_joint_symmetry_plane_loss(cfg)
        print("[train] MODE: True Joint Symmetric Plane Diffusion")

    loss_fn = (
        None
        if (
            use_two_priors
            or use_sym_plane
            or use_joint_sym_plane
            or use_true_joint_sym_plane
        )
        else build_loss(cfg)
    )
    steps_per_epoch = (
        math.ceil(len(ds) / cfg["train"]["batch_size"]) if len(ds) > 0 else 0
    )
    opt, scheduler, total_steps = build_optimizer_and_scheduler(
        cfg, model, steps_per_epoch
    )

    ema_cfg = cfg.get("ema", {}) or {}
    ema = None
    ema_buffer_pairs = None
    if bool(ema_cfg.get("use", False)):
        ema, ema_buffer_pairs = build_ema_model(model, ema_cfg)
        decay = float(ema_cfg.get("decay", ema_cfg.get("beta", 0.999)))
        warmup_steps = int(ema_cfg.get("warmup_steps", 0) or 0)
        warmup_init = float(ema_cfg.get("warmup_init", 0.0))
        print(
            f"[train] EMA enabled: decay={decay} warmup_steps={warmup_steps} warmup_init={warmup_init}"
        )

    print("\nStarting training...")
    train_start_time = time.time()

    amp_cfg = cfg.get("train", {})
    amp_enabled = bool(amp_cfg.get("amp", False)) and (device.type == "cuda")
    amp_dtype_name = str(amp_cfg.get("amp_dtype", "fp16")).lower()
    if amp_dtype_name not in {"fp16", "bf16"}:
        raise ValueError(
            f"train.amp_dtype must be 'fp16' or 'bf16', got: {amp_dtype_name}"
        )
    amp_dtype = torch.float16 if amp_dtype_name == "fp16" else torch.bfloat16
    amp_mod = getattr(torch, "amp", None)
    amp_grad_scaler = (
        getattr(amp_mod, "GradScaler", None) if amp_mod is not None else None
    )
    amp_autocast = getattr(amp_mod, "autocast", None) if amp_mod is not None else None
    if amp_grad_scaler is not None and amp_autocast is not None:
        scaler = amp_grad_scaler(
            "cuda", enabled=bool(amp_enabled and amp_dtype == torch.float16)
        )
        autocast_ctx = (
            (lambda: amp_autocast("cuda", dtype=amp_dtype))
            if amp_enabled
            else (lambda: nullcontext())
        )
    else:
        scaler = torch.cuda.amp.GradScaler(
            enabled=bool(amp_enabled and amp_dtype == torch.float16)
        )
        autocast_ctx = (
            (lambda: torch.cuda.amp.autocast(dtype=amp_dtype))
            if amp_enabled
            else (lambda: nullcontext())
        )
    if amp_enabled:
        print(f"[train] AMP enabled: dtype={amp_dtype_name}")

    training_history: dict[str, object] = {
        "config": cfg,
        "timestamp": timestamp if not resume_ckpt_path else "",
        "run_id": run_id if not resume_ckpt_path else run_name,
        "run_name": run_name,
        "epochs": [],
        "best_epoch": None,
        "best_loss": None,
    }

    best_loss = float("inf")
    global_step = 0
    start_epoch = 0

    if resume_ckpt_path:
        from src.utils.checkpoint import load_resume_ckpt
        print(f"[train] Resuming full state from checkpoint: {resume_ckpt_path}")
        resume_data = load_resume_ckpt(
            ckpt_path=resume_ckpt_path,
            model=model,
            optimizer=opt,
            scheduler=scheduler,
            scaler=scaler,
            ema=ema,
            device=device,
        )
        start_epoch = resume_data["epoch"]
        global_step = resume_data["global_step"]
        best_loss = resume_data["best_loss"]
        if resume_data.get("training_history") is not None:
            training_history = resume_data["training_history"]
        elif (out_dir / "training_history.json").exists():
            try:
                with open(out_dir / "training_history.json", "r", encoding="utf-8") as f:
                    training_history = json.load(f)
            except Exception:
                pass
        print(
            f"[train] Resumed successfully: epoch={start_epoch}, "
            f"global_step={global_step}, best_loss={best_loss:.6f}"
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(start_epoch, cfg["train"]["epochs"]):
        epoch_start_time = time.time()
        epoch_loss_sum = 0.0
        epoch_steps = 0

        epoch_mse_z_sum = 0.0
        epoch_mse_h_sum = 0.0

        epoch_loss_diff_sum = 0.0
        epoch_loss_sym_sum = 0.0
        epoch_loss_plane_sum = 0.0
        epoch_loss_recon_sum = 0.0
        epoch_loss_plane_cons_sum = 0.0

        for batch_item in dl:
            sub_batches = batch_item if isinstance(batch_item, list) else [batch_item]
            for batch in sub_batches:
                x0, plane0 = unpack_batch(batch, device)
                mse_z = torch.tensor(0.0, device=device)
                mse_h = torch.tensor(0.0, device=device)
                loss_diff = torch.tensor(0.0, device=device)
                loss_sym = torch.tensor(0.0, device=device)
                loss_plane = torch.tensor(0.0, device=device)
                loss_recon = torch.tensor(0.0, device=device)
                loss_plane_cons = torch.tensor(0.0, device=device)
                B = x0.shape[0]
                t = sample_timesteps(B, T, device)

                with autocast_ctx():
                    if use_two_priors:
                        with torch.no_grad():
                            z0, h0 = autoencoder.encode_split(x0, sample=True)

                        t_z = sample_timesteps(B, T, device)
                        t_h = sample_timesteps(B, T, device)

                        z_t, eps_z = forward.add_noise(z0, t_z)
                        h_t, eps_h = forward.add_noise(h0, t_h)

                        eps_pred_z = model.ddm_z(z_t, t_z)
                        eps_pred_h = model.ddm_h(h_t, z0, t_h)

                        mse_z = torch.mean((eps_pred_z - eps_z) ** 2)
                        mse_h = torch.mean((eps_pred_h - eps_h) ** 2)
                        w_z = float(cfg.get("loss", {}).get("w_z", 1.0))
                        w_h = float(cfg.get("loss", {}).get("w_h", 1.0))
                        loss = (w_z * mse_z) + (w_h * mse_h)
                    elif use_sym_plane:
                        x_t, eps = forward.add_noise(x0, t)
                        result = model(x_t, t)
                        loss, loss_diff, loss_sym = sym_plane_loss_fn(
                            result,
                            eps,
                            x_t,
                            x0,
                            alpha_bars[t],
                            current_step=global_step,
                        )
                    elif use_joint_sym_plane:
                        joint_mode_cfg = get_joint_mode_config(cfg)
                        plane_target = resolve_plane_target(
                            cfg,
                            batch_size=B,
                            device=x0.device,
                            dtype=x0.dtype,
                            plane0=plane0,
                        )
                        if plane_target is None:
                            raise ValueError(
                                "Joint symmetry training requires a plane target (dataset labels or fixed axis)"
                            )
                        x_t, eps = forward.add_noise(x0, t)
                        if infer_plane_mode_enabled(cfg):
                            plane_t, eps_plane = forward.add_noise(plane_target, t)
                            selection_plane = select_training_plane(
                                plane_target, cfg, global_step, plane_t=plane_t
                            )
                        else:
                            plane_t, eps_plane = None, None
                            selection_plane = plane_target
                        if joint_mode_cfg.geometry_mode == "half":
                            ref_mode = get_selection_reference_mode(
                                cfg, context="train"
                            )
                            if ref_mode == "x0":
                                selection_reference_points = x0
                            elif ref_mode in {"xt", "x_t"}:
                                selection_reference_points = x_t
                            else:
                                raise ValueError(
                                    "Invalid train_selection_reference_mode. Expected 'x0' or 'x_t'"
                                )
                        else:
                            selection_reference_points = None
                        result = model(
                            x_t,
                            plane_t,
                            t,
                            alpha_bars[t],
                            selection_plane=selection_plane,
                            selection_reference_points=selection_reference_points,
                        )
                        loss, loss_diff, loss_plane, loss_recon, loss_plane_cons = (
                            joint_sym_plane_loss_fn(
                                result,
                                eps,
                                eps_plane,
                                x_t,
                                x0,
                                plane_target,
                                alpha_bars[t],
                                current_step=global_step,
                            )
                        )
                    elif use_true_joint_sym_plane:
                        joint_mode_cfg = cfg.get("joint_symmetry", {}) or {}
                        plane_target = resolve_plane_target(
                            cfg,
                            batch_size=B,
                            device=x0.device,
                            dtype=x0.dtype,
                            plane0=plane0,
                        )
                        if plane_target is None:
                            raise ValueError(
                                "True Joint symmetry training requires a plane target"
                            )

                        geo_mode = (
                            model.geometry_mode
                            if hasattr(model, "geometry_mode")
                            else "half"
                        )

                        if geo_mode == "half":
                            soft_cut = bool(joint_mode_cfg.get("soft_cut", False))
                            soft_cut_margin = (
                                float(joint_mode_cfg.get("soft_cut_margin", 0.05))
                                if soft_cut
                                else 0.0
                            )
                            from src.utils.symmetry_planes import select_signed_half

                            with torch.no_grad():
                                _, indices = select_signed_half(
                                    x0,
                                    plane_target,
                                    prefer_positive=True,
                                    margin=soft_cut_margin,
                                )
                                x0_input = torch.gather(
                                    x0,
                                    1,
                                    indices.unsqueeze(-1).expand(-1, -1, x0.shape[-1]),
                                )
                        else:
                            x0_input = x0

                        x_t, eps = forward.add_noise(x0_input, t)
                        plane_t, eps_plane = forward.add_noise(plane_target, t)

                        # Keep inactive-slot noise by default (correct DDPM objective for x0=0 slots).
                        mask_inactive_plane_noise = bool(
                            joint_mode_cfg.get("mask_inactive_plane_noise", False)
                        )
                        if mask_inactive_plane_noise:
                            active_threshold = float(
                                joint_mode_cfg.get(
                                    "inactive_plane_norm_threshold", 1e-5
                                )
                            )
                            active_mask = (
                                plane_target[..., :3].norm(dim=-1) > active_threshold
                            )
                            plane_t = zero_inactive_planes(
                                plane_t * active_mask.unsqueeze(-1),
                                threshold=active_threshold,
                            )
                            eps_plane = zero_inactive_planes(
                                eps_plane * active_mask.unsqueeze(-1),
                                threshold=active_threshold,
                            )

                        result = model(
                            x_t=x_t,
                            plane_t=plane_t,
                            t=t,
                            x0_input=x0_input,
                        )

                        (
                            loss,
                            loss_diff,
                            loss_plane,
                            loss_recon,
                            loss_plane_cons,
                            loss_boundary,
                        ) = true_joint_sym_plane_loss_fn(
                            result,
                            eps_points=eps,
                            eps_plane=eps_plane,
                            x_t=x_t,
                            plane_t=plane_t,
                            x0=x0,
                            x0_input=x0_input,
                            plane0=plane_target,
                            alpha_bar_t=alpha_bars[t],
                            current_step=global_step,
                        )
                    elif use_latent:
                        with torch.no_grad():
                            if isinstance(autoencoder, LionAutoencoder):
                                z0 = autoencoder.encode(x0, sample=True)
                            else:
                                z0 = autoencoder.encode(x0)
                        z_t, eps = forward.add_noise(z0, t)
                        eps_pred = model(z_t, t)
                        assert loss_fn is not None
                        loss = loss_fn(
                            eps_pred,
                            eps,
                            alpha_bar_t=alpha_bars[t],
                            current_step=global_step,
                        )
                    else:
                        x_t, eps = forward.add_noise(x0, t)
                        kwargs = {}
                        if (
                            use_symmetry_classes
                            and isinstance(batch, dict)
                            and "symmetry_plane_mask" in batch
                        ):
                            kwargs["c"] = batch["symmetry_plane_mask"].to(device)
                        eps_pred = model(x_t, t, **kwargs)
                        assert loss_fn is not None
                        loss = loss_fn(
                            eps_pred,
                            eps,
                            alpha_bar_t=alpha_bars[t],
                            current_step=global_step,
                            x_t=x_t,
                        )

                loss_is_finite = bool(torch.isfinite(loss).all().item())
                step_applied = False
                opt.zero_grad(set_to_none=True)
                if not loss_is_finite:
                    if global_step % 50 == 0 or global_step < 50:
                        print(f"[train][WARN] Non-finite loss ({float(loss.detach().item())}) at epoch={epoch} step={global_step}; skipping update.")
                elif scaler.is_enabled():
                    scale_before = scaler.get_scale()
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(opt)
                    scaler.update()
                    step_applied = (scaler.get_scale() >= scale_before)
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    opt.step()
                    step_applied = True

                if scheduler is not None and step_applied:
                    scheduler.step()

                if ema is not None and step_applied:
                    ema.update_parameters(model)
                    if ema_buffer_pairs is not None:
                        for eb, b in ema_buffer_pairs:
                            eb.copy_(b)

            global_step += 1
            loss_val = float(loss.detach().item())
            if math.isfinite(loss_val):
                epoch_loss_sum += loss_val
                epoch_steps += 1

            if use_two_priors:
                epoch_mse_z_sum += float(mse_z.detach().item())
                epoch_mse_h_sum += float(mse_h.detach().item())

            if use_sym_plane:
                epoch_loss_diff_sum += float(loss_diff.detach().item())
                epoch_loss_sym_sum += float(loss_sym.detach().item())
            if use_joint_sym_plane or use_true_joint_sym_plane:
                epoch_loss_diff_sum += float(loss_diff.detach().item())
                epoch_loss_plane_sum += float(loss_plane.detach().item())
                epoch_loss_recon_sum += float(loss_recon.detach().item())
                epoch_loss_plane_cons_sum += float(loss_plane_cons.detach().item())

            if global_step % cfg["train"]["log_every"] == 0:
                current_lr = opt.param_groups[0]["lr"]
                if use_two_priors:
                    print(
                        f"[epoch {epoch}] step {global_step} | loss={loss.item():.6f} "
                        f"| mse_z={float(mse_z.detach().item()):.6f} | mse_h={float(mse_h.detach().item()):.6f} "
                        f"| lr={current_lr:.6f}"
                    )
                elif use_sym_plane:
                    print(
                        f"[epoch {epoch}] step {global_step} | loss={loss.item():.6f} "
                        f"| loss_diff={float(loss_diff.detach().item()):.6f} "
                        f"| loss_sym={float(loss_sym.detach().item()):.6f} "
                        f"| lr={current_lr:.6f}"
                    )
                elif use_joint_sym_plane or use_true_joint_sym_plane:
                    print(
                        f"[epoch {epoch}] step {global_step} | loss={loss.item():.6f} "
                        f"| loss_diff={float(loss_diff.detach().item()):.6f} "
                        f"| loss_plane={float(loss_plane.detach().item()):.6f} "
                        f"| loss_recon={float(loss_recon.detach().item()):.6f} "
                        f"| loss_plane_cons={float(loss_plane_cons.detach().item()):.6f} "
                        f"| lr={current_lr:.6f}"
                    )
                else:
                    print(
                        f"[epoch {epoch}] step {global_step} | loss={loss.item():.6f} | lr={current_lr:.6f}"
                    )

        val_loss = None
        val_mse_z = None
        val_mse_h = None
        val_loss_diff = None
        val_loss_sym = None
        val_loss_plane = None
        val_loss_recon = None
        val_loss_plane_cons = None
        val_every = int(cfg.get("train", {}).get("val_every", 10))
        should_val = ((epoch + 1) % val_every == 0 or (epoch + 1) == cfg["train"]["epochs"])
        if dl_val is not None and len(splits["val"]) > 0 and should_val:
            model_to_eval = ema.module if ema is not None else model
            model_to_eval.eval()
            v_sum = 0.0
            v_steps = 0

            v_mse_z_sum = 0.0
            v_mse_h_sum = 0.0
            v_loss_diff_sum = 0.0
            v_loss_sym_sum = 0.0
            v_loss_plane_sum = 0.0
            v_loss_recon_sum = 0.0
            v_loss_plane_cons_sum = 0.0
            seed_val = int(cfg.get("seed", 0) or 0) + 12345
            g_val = torch.Generator()
            g_val.manual_seed(seed_val)
            with torch.no_grad():
                for batch_item in dl_val:
                    sub_batches = (
                        batch_item if isinstance(batch_item, list) else [batch_item]
                    )
                    for batch in sub_batches:
                        x0, plane0 = unpack_batch(batch, device)
                        B = x0.shape[0]
                        t = torch.randint(
                            low=0, high=T, size=(B,), generator=g_val, dtype=torch.long
                        ).to(device)

                        with autocast_ctx():
                            if use_two_priors:
                                z0, h0 = autoencoder.encode_split(x0, sample=False)
                                t_z = torch.randint(
                                    0, T, (B,), generator=g_val, dtype=torch.long
                                ).to(device)
                                t_h = torch.randint(
                                    0, T, (B,), generator=g_val, dtype=torch.long
                                ).to(device)
                                z_t, eps_z = forward.add_noise(z0, t_z)
                                h_t, eps_h = forward.add_noise(h0, t_h)
                                eps_pred_z = model_to_eval.ddm_z(z_t, t_z)
                                eps_pred_h = model_to_eval.ddm_h(h_t, z0, t_h)
                                mse_z = torch.mean((eps_pred_z - eps_z) ** 2)
                                mse_h = torch.mean((eps_pred_h - eps_h) ** 2)
                                w_z = float(cfg.get("loss", {}).get("w_z", 1.0))
                                w_h = float(cfg.get("loss", {}).get("w_h", 1.0))
                                l = (w_z * mse_z) + (w_h * mse_h)
                                v_mse_z_sum += float(mse_z.detach().item())
                                v_mse_h_sum += float(mse_h.detach().item())
                            elif use_sym_plane:
                                x_t, eps = forward.add_noise(x0, t)
                                result = model_to_eval(x_t, t)
                                l, ld, ls = sym_plane_loss_fn(
                                    result,
                                    eps,
                                    x_t,
                                    x0,
                                    alpha_bars[t],
                                    current_step=global_step,
                                )
                                v_loss_diff_sum += float(ld.item())
                                v_loss_sym_sum += float(ls.item())
                            elif use_joint_sym_plane:
                                joint_mode_cfg = get_joint_mode_config(cfg)
                                plane_target = resolve_plane_target(
                                    cfg,
                                    batch_size=B,
                                    device=x0.device,
                                    dtype=x0.dtype,
                                    plane0=plane0,
                                )
                                if plane_target is None:
                                    raise ValueError(
                                        "Joint symmetry validation requires a plane target (dataset labels or fixed axis)"
                                    )
                                x_t, eps = forward.add_noise(x0, t)
                                if infer_plane_mode_enabled(cfg):
                                    plane_t, eps_plane = forward.add_noise(
                                        plane_target, t
                                    )
                                    selection_plane = select_training_plane(
                                        plane_target, cfg, global_step, plane_t=plane_t
                                    )
                                else:
                                    plane_t, eps_plane = None, None
                                    selection_plane = plane_target
                                if joint_mode_cfg.geometry_mode == "half":
                                    ref_mode = get_selection_reference_mode(
                                        cfg, context="train"
                                    )
                                    if ref_mode == "x0":
                                        selection_reference_points = x0
                                    elif ref_mode in {"xt", "x_t"}:
                                        selection_reference_points = x_t
                                    else:
                                        raise ValueError(
                                            "Invalid train_selection_reference_mode. Expected 'x0' or 'x_t'"
                                        )
                                else:
                                    selection_reference_points = None
                                result = model_to_eval(
                                    x_t,
                                    plane_t,
                                    t,
                                    alpha_bars[t],
                                    selection_plane=selection_plane,
                                    selection_reference_points=selection_reference_points,
                                )
                                l, ld, lp, lr, lc = joint_sym_plane_loss_fn(
                                    result,
                                    eps,
                                    eps_plane,
                                    x_t,
                                    x0,
                                    plane_target,
                                    alpha_bars[t],
                                    current_step=global_step,
                                )
                                v_loss_diff_sum += float(ld.item())
                                v_loss_plane_sum += float(lp.item())
                                v_loss_recon_sum += float(lr.item())
                                v_loss_plane_cons_sum += float(lc.item())
                            elif use_true_joint_sym_plane:
                                plane_target = resolve_plane_target(
                                    cfg,
                                    batch_size=B,
                                    device=x0.device,
                                    dtype=x0.dtype,
                                    plane0=plane0,
                                )
                                if plane_target is None:
                                    raise ValueError(
                                        "True Joint symmetry validation requires a plane target"
                                    )

                                geo_mode = (
                                    model_to_eval.geometry_mode
                                    if hasattr(model_to_eval, "geometry_mode")
                                    else "half"
                                )

                                if geo_mode == "half":
                                    from src.utils.symmetry_planes import (
                                        select_signed_half,
                                    )

                                    _, indices = select_signed_half(
                                        x0, plane_target, prefer_positive=True
                                    )
                                    x0_input = torch.gather(
                                        x0,
                                        1,
                                        indices.unsqueeze(-1).expand(
                                            -1, -1, x0.shape[-1]
                                        ),
                                    )
                                else:
                                    x0_input = x0

                                x_t, eps = forward.add_noise(x0_input, t)
                                plane_t, eps_plane = forward.add_noise(plane_target, t)

                                # Force the offset to 0 for true joint diffusion since model doesn't predict it
                                plane_t[..., 3] = 0.0
                                eps_plane[..., 3] = 0.0
                                joint_cfg_local = cfg.get("joint_symmetry", {}) or {}
                                mask_inactive_plane_noise = bool(
                                    joint_cfg_local.get(
                                        "mask_inactive_plane_noise", False
                                    )
                                )
                                if mask_inactive_plane_noise:
                                    active_threshold = float(
                                        joint_cfg_local.get(
                                            "inactive_plane_norm_threshold", 1e-5
                                        )
                                    )
                                    active_mask = (
                                        plane_target[..., :3].norm(dim=-1)
                                        > active_threshold
                                    )
                                    plane_t = zero_inactive_planes(
                                        plane_t * active_mask.unsqueeze(-1),
                                        threshold=active_threshold,
                                    )
                                    eps_plane = zero_inactive_planes(
                                        eps_plane * active_mask.unsqueeze(-1),
                                        threshold=active_threshold,
                                    )

                                result = model_to_eval(
                                    x_t=x_t,
                                    plane_t=plane_t,
                                    t=t,
                                    x0_input=x0_input,
                                )

                                l, ld, lp, lr, lc, lb = true_joint_sym_plane_loss_fn(
                                    result,
                                    eps_points=eps,
                                    eps_plane=eps_plane,
                                    x_t=x_t,
                                    plane_t=plane_t,
                                    x0=x0,
                                    x0_input=x0_input,
                                    plane0=plane_target,
                                    alpha_bar_t=alpha_bars[t],
                                )
                                v_loss_diff_sum += float(ld.item())
                                v_loss_plane_sum += float(lp.item())
                                v_loss_recon_sum += float(lr.item())
                                v_loss_plane_cons_sum += float(lc.item())
                            elif use_latent:
                                z0 = autoencoder.encode(x0)
                                z_t, eps = forward.add_noise(z0, t)
                                eps_pred = model_to_eval(z_t, t)
                                assert loss_fn is not None
                                l = loss_fn(
                                    eps_pred,
                                    eps,
                                    alpha_bar_t=alpha_bars[t],
                                    current_step=global_step,
                                )
                            else:
                                x_t, eps = forward.add_noise(x0, t)
                                kwargs = {}
                                if (
                                    use_symmetry_classes
                                    and isinstance(batch, dict)
                                    and "symmetry_plane_mask" in batch
                                ):
                                    kwargs["c"] = batch["symmetry_plane_mask"].to(
                                        device
                                    )
                                eps_pred = model_to_eval(x_t, t, **kwargs)
                                assert loss_fn is not None
                                l = loss_fn(
                                    eps_pred,
                                    eps,
                                    alpha_bar_t=alpha_bars[t],
                                    current_step=global_step,
                                )

                        v_sum += float(l.item())
                        v_steps += 1
            val_loss = v_sum / max(1, v_steps)
            if use_two_priors:
                val_mse_z = v_mse_z_sum / max(1, v_steps)
                val_mse_h = v_mse_h_sum / max(1, v_steps)
            if use_sym_plane:
                val_loss_diff = v_loss_diff_sum / max(1, v_steps)
                val_loss_sym = v_loss_sym_sum / max(1, v_steps)
            if use_joint_sym_plane or use_true_joint_sym_plane:
                val_loss_diff = v_loss_diff_sum / max(1, v_steps)
                val_loss_plane = v_loss_plane_sum / max(1, v_steps)
                val_loss_recon = v_loss_recon_sum / max(1, v_steps)
                val_loss_plane_cons = v_loss_plane_cons_sum / max(1, v_steps)
            model.train()
            if ema is not None:
                ema.module.train()

        epoch_time = time.time() - epoch_start_time
        avg_epoch_loss = (epoch_loss_sum / epoch_steps) if epoch_steps > 0 else float("nan")
        avg_epoch_mse_z = (
            (epoch_mse_z_sum / max(1, epoch_steps)) if use_two_priors else None
        )
        avg_epoch_mse_h = (
            (epoch_mse_h_sum / max(1, epoch_steps)) if use_two_priors else None
        )
        avg_epoch_loss_diff = (
            (epoch_loss_diff_sum / max(1, epoch_steps))
            if (use_sym_plane or use_joint_sym_plane or use_true_joint_sym_plane)
            else None
        )
        avg_epoch_loss_sym = (
            (epoch_loss_sym_sum / max(1, epoch_steps)) if use_sym_plane else None
        )
        avg_epoch_loss_plane = (
            (epoch_loss_plane_sum / max(1, epoch_steps))
            if (use_joint_sym_plane or use_true_joint_sym_plane)
            else None
        )
        avg_epoch_loss_recon = (
            (epoch_loss_recon_sum / max(1, epoch_steps))
            if (use_joint_sym_plane or use_true_joint_sym_plane)
            else None
        )
        avg_epoch_loss_plane_cons = (
            (epoch_loss_plane_cons_sum / max(1, epoch_steps))
            if (use_joint_sym_plane or use_true_joint_sym_plane)
            else None
        )
        if val_loss is not None:
            if use_two_priors and val_mse_z is not None and val_mse_h is not None:
                print(
                    f"== Epoch {epoch} done. Avg loss: {avg_epoch_loss:.6f} "
                    f"(mse_z={avg_epoch_mse_z:.6f}, mse_h={avg_epoch_mse_h:.6f}) "
                    f"| Val loss: {val_loss:.6f} (mse_z={val_mse_z:.6f}, mse_h={val_mse_h:.6f}) "
                    f"| Time: {epoch_time:.2f}s =="
                )
            elif (
                use_sym_plane and val_loss_diff is not None and val_loss_sym is not None
            ):
                print(
                    f"== Epoch {epoch} done. Avg loss: {avg_epoch_loss:.6f} "
                    f"(diff={avg_epoch_loss_diff:.6f}, sym={avg_epoch_loss_sym:.6f}) "
                    f"| Val loss: {val_loss:.6f} (diff={val_loss_diff:.6f}, sym={val_loss_sym:.6f}) "
                    f"| Time: {epoch_time:.2f}s =="
                )
            elif (
                (use_joint_sym_plane or use_true_joint_sym_plane)
                and val_loss_diff is not None
                and val_loss_plane is not None
            ):
                print(
                    f"== Epoch {epoch} done. Avg loss: {avg_epoch_loss:.6f} "
                    f"(diff={avg_epoch_loss_diff:.6f}, plane={avg_epoch_loss_plane:.6f}, recon={avg_epoch_loss_recon:.6f}, plane_cons={avg_epoch_loss_plane_cons:.6f}) "
                    f"| Val loss: {val_loss:.6f} (diff={val_loss_diff:.6f}, plane={val_loss_plane:.6f}, recon={val_loss_recon:.6f}, plane_cons={val_loss_plane_cons:.6f}) "
                    f"| Time: {epoch_time:.2f}s =="
                )
            else:
                print(
                    f"== Epoch {epoch} done. Avg loss: {avg_epoch_loss:.6f} | Val loss: {val_loss:.6f} | Time: {epoch_time:.2f}s =="
                )
        else:
            print(
                f"== Epoch {epoch} done. Avg loss: {avg_epoch_loss:.6f} | Time: {epoch_time:.2f}s =="
            )

        peak_vram_allocated_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            if device.type == "cuda"
            else None
        )
        peak_vram_reserved_mb = (
            float(torch.cuda.max_memory_reserved(device) / (1024 ** 2))
            if device.type == "cuda"
            else None
        )
        if peak_vram_allocated_mb is not None:
            prev_alloc = training_history.get("peak_vram_allocated_mb")
            training_history["peak_vram_allocated_mb"] = (
                max(float(prev_alloc), peak_vram_allocated_mb)
                if prev_alloc is not None
                else peak_vram_allocated_mb
            )
        if peak_vram_reserved_mb is not None:
            prev_res = training_history.get("peak_vram_reserved_mb")
            training_history["peak_vram_reserved_mb"] = (
                max(float(prev_res), peak_vram_reserved_mb)
                if prev_res is not None
                else peak_vram_reserved_mb
            )

        epoch_metadata: dict[str, object] = {
            "epoch": epoch,
            "avg_loss": avg_epoch_loss,
            "val_loss": val_loss,
            "time": epoch_time,
            "global_step": global_step,
        }
        if peak_vram_allocated_mb is not None:
            epoch_metadata["peak_vram_allocated_mb"] = peak_vram_allocated_mb
        if peak_vram_reserved_mb is not None:
            epoch_metadata["peak_vram_reserved_mb"] = peak_vram_reserved_mb
        if use_two_priors:
            epoch_metadata["avg_mse_z"] = avg_epoch_mse_z
            epoch_metadata["avg_mse_h"] = avg_epoch_mse_h
            epoch_metadata["val_mse_z"] = val_mse_z
            epoch_metadata["val_mse_h"] = val_mse_h
        if use_sym_plane:
            epoch_metadata["avg_loss_diff"] = avg_epoch_loss_diff
            epoch_metadata["avg_loss_sym"] = avg_epoch_loss_sym
            epoch_metadata["val_loss_diff"] = val_loss_diff
            epoch_metadata["val_loss_sym"] = val_loss_sym
        if use_joint_sym_plane:
            epoch_metadata["avg_loss_diff"] = avg_epoch_loss_diff
            epoch_metadata["avg_loss_plane"] = avg_epoch_loss_plane
            epoch_metadata["avg_loss_recon"] = avg_epoch_loss_recon
            epoch_metadata["avg_loss_plane_cons"] = avg_epoch_loss_plane_cons
            epoch_metadata["val_loss_diff"] = val_loss_diff
            epoch_metadata["val_loss_plane"] = val_loss_plane
            epoch_metadata["val_loss_recon"] = val_loss_recon
            epoch_metadata["val_loss_plane_cons"] = val_loss_plane_cons
        training_history["epochs"].append(epoch_metadata)

        ckpt_metadata: dict[str, object] = {
            "epoch": epoch,
            "loss": avg_epoch_loss,
            "timestamp": timestamp,
            "config": cfg,
        }

        ema_state = ema.module.state_dict() if ema is not None else None

        if (epoch + 1) % 50 == 0:
            save_ckpt(
                model,
                run_root,
                run_name,
                f"epoch_{epoch:03d}.pt",
                metadata=ckpt_metadata,
                ema_state=ema_state,
            )

        save_last_every = max(1, int(cfg.get("train", {}).get("save_last_every", 1)))
        if (epoch + 1) % save_last_every == 0 or (epoch + 1) == cfg["train"]["epochs"]:
            save_ckpt(
                model,
                run_root,
                run_name,
                "last.pt",
                metadata=ckpt_metadata,
                ema_state=ema_state,
                optimizer=opt,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch + 1,
                global_step=global_step,
                best_loss=best_loss,
                training_history=training_history,
            )

        sel = val_loss if (val_loss is not None and math.isfinite(val_loss)) else avg_epoch_loss
        if sel is not None and math.isfinite(sel) and sel < best_loss:
            best_loss = sel
            training_history["best_epoch"] = epoch
            training_history["best_loss"] = best_loss
            ckpt_path = save_ckpt(
                model,
                run_root,
                run_name,
                "best.pt",
                metadata=ckpt_metadata,
                ema_state=ema_state,
            )
            print(f"Best model saved at: {ckpt_path} (loss={best_loss:.6f})")

        save_training_history(run_root, run_name, training_history)

        if (
            use_joint_sym_plane
            and joint_debug_cfg["enabled"]
            and (epoch % max(1, joint_debug_cfg["print_every"]) == 0)
        ):
            model_to_debug = ema.module if ema is not None else model
            model_to_debug.eval()
            debug_metrics = run_joint_plane_debug_snapshot(
                model_to_debug,
                forward,
                alpha_bars,
                debug_batch,
                cfg,
                timesteps=_resolve_debug_timesteps(joint_debug_cfg["timesteps"], T),
                recon_metric=joint_debug_cfg["metric"],
                global_step=global_step,
                epoch=epoch,
            )
            if debug_metrics is not None:
                debug_history_path.parent.mkdir(parents=True, exist_ok=True)
                with open(debug_history_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(debug_metrics) + "\n")
            model.train()
            if ema is not None:
                ema.module.train()

    total_time = time.time() - train_start_time
    if training_history.get("epochs"):
        recorded_time = sum(float(ep.get("time", 0.0)) for ep in training_history["epochs"])
        if recorded_time > 0:
            total_time = recorded_time
    training_history["total_time"] = total_time
    save_training_history(run_root, run_name, training_history)
    vram_summary = ""
    if training_history.get("peak_vram_allocated_mb") is not None:
        vram_summary = (
            f" | Peak VRAM: {training_history['peak_vram_allocated_mb']:.1f} MB alloc "
            f"/ {training_history.get('peak_vram_reserved_mb', 0.0):.1f} MB reserved"
        )
    print(
        f"\nEntrenamiento finalizado. Tiempo total: {total_time:.2f}s ({total_time / 60:.2f}min){vram_summary}"
    )


if __name__ == "__main__":
    main()
