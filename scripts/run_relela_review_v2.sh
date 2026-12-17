#!/usr/bin/env bash
# =============================================================================
# Master Reproducible Runner for Review v2 Experiments on `relela`
#
# Run from inside `sym-noise-3d/` on the remote RTX 3090 server (`relela`).
#
# Stages (ordered from fastest to slowest):
#   stage 0 (~5 sec)  : Audit original May LION VAE cfg.yml weights (§0 proof)
#   stage 1 (~5 min)  : Exp A — Vanilla DiT (1024) vs GT-1024-FPS (K=3, no sampling) (§1.2)
#   stage 2 (~1 h)    : Exp B — Static X `raw` mode for s1 & s2 + RTX 3090 raw efficiency (§1.1)
#   stage 3 (~3 h)    : Exp C — Re-evaluate converged DiT + Loss Symmetry ckpts (ep 899/799/949) (§2 Bug #1)
#   stage 4 (~40 min) : Exp D — Oracle-plane diagnostic on Joint Orthogonal & Dihedral s0 (§1.5 Option a)
#   stage 5 (~25 h)   : Retrain + eval DiT + Symmetry Noise (s0, s1, s2) after Bug #2 index-flip fix
#                       (Can run 3 GPUs in parallel: --stage 5 --seeds "0" --gpu 0, etc.)
#
# Examples:
#   bash scripts/run_relela_review_v2.sh --stage 1 --gpu 0 --runs_root runs_final_big
#   bash scripts/run_relela_review_v2.sh --stage 2 --gpu 0 --runs_root runs_final_big
#   bash scripts/run_relela_review_v2.sh --stage 3 --gpu 0 --runs_root runs_final_big
#   bash scripts/run_relela_review_v2.sh --stage 4 --gpu 0 --runs_root runs_final_big
#   bash scripts/run_relela_review_v2.sh --stage 5 --seeds "0" --gpu 0
#   bash scripts/run_relela_review_v2.sh --stage 5 --seeds "1" --gpu 1
#   bash scripts/run_relela_review_v2.sh --stage 5 --seeds "2" --gpu 2
#   bash scripts/run_relela_review_v2.sh --stage all --gpu 0 --dry_run
# =============================================================================
set -euo pipefail

STAGE="all"
GPU=""
RUNS_ROOT="runs_final_big"
DATA_ROOT="/data/rtapiag/ShapeNetCore"
LION_EXP_ROOT="../exp"
OUT_ROOT="results_review_v2"
SEEDS="0 1 2"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)         STAGE="$2"; shift 2 ;;
    --gpu)           GPU="$2"; shift 2 ;;
    --runs_root)     RUNS_ROOT="$2"; shift 2 ;;
    --data_root)     DATA_ROOT="$2"; shift 2 ;;
    --lion_exp_root) LION_EXP_ROOT="$2"; shift 2 ;;
    --out_root)      OUT_ROOT="$2"; shift 2 ;;
    --seeds)         SEEDS="$2"; shift 2 ;;
    --dry_run)       DRY_RUN=1; shift 1 ;;
    -h|--help)
      sed -n '2,28p' "$0"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -n "$GPU" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU"
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p "$OUT_ROOT"
fi

run_cmd() {
  echo ""
  echo ">>> $*"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    eval "$@"
  fi
}

find_run_dir() {
  local pattern="$1"
  local found
  found=$(find "$RUNS_ROOT" -maxdepth 2 -type d -name "$pattern" 2>/dev/null | sort | head -n 1 || true)
  if [[ -z "$found" ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "${RUNS_ROOT}/${pattern}"
      return 0
    fi
    echo "[ERROR] Could not find run directory matching '${pattern}' under '${RUNS_ROOT}'" >&2
    exit 1
  fi
  echo "$found"
}

# -----------------------------------------------------------------------------
# STAGE 0: Audit original May LION VAE cfg.yml weights (§0 proof log)
# -----------------------------------------------------------------------------
stage_0() {
  echo "========================================================================="
  echo " STAGE 0: Audit LION May VAE cfg.yml weights (§0)"
  echo "========================================================================="
  run_cmd "grep -rnE 'recon_weight|latent_weight|recon_loss_type|latent_loss_reduction|weight_recont|loss_type' \
    '${LION_EXP_ROOT}'/05*/airplane/*hvae*/cfg.yml 2>/dev/null \
    | tee '${OUT_ROOT}/stage0_lion_vae_weights_audit.txt' || true"
}

# -----------------------------------------------------------------------------
# STAGE 1: Exp A — Vanilla DiT (1024) vs GT-1024-FPS (K=3, no sampling) (§1.2)
# -----------------------------------------------------------------------------
stage_1() {
  echo "========================================================================="
  echo " STAGE 1 (Exp A): Vanilla DiT (1024) vs GT-1024-FPS (K=3, ~5 min)"
  echo "========================================================================="
  local d0 d1 d2
  d0=$(find_run_dir "pointtransformer_dit_baseline_1024_big_s0_*")
  d1=$(find_run_dir "pointtransformer_dit_baseline_1024_big_s1_*")
  d2=$(find_run_dir "pointtransformer_dit_baseline_1024_big_s2_*")
  run_cmd "python scripts/eval_vanilla_1024_fps_gt.py \
    --run_dirs '${d0}' '${d1}' '${d2}' \
    --data_root '${DATA_ROOT}' \
    --out_dir '${OUT_ROOT}/exp_a_vanilla_1024_fps_gt'"
}

# -----------------------------------------------------------------------------
# STAGE 2: Exp B — Static X `raw` mode (s1 & s2; s0 already done) + efficiency
# -----------------------------------------------------------------------------
stage_2() {
  echo "========================================================================="
  echo " STAGE 2 (Exp B): Static X 'raw' mode for s1 & s2 + raw efficiency (§1.1)"
  echo "========================================================================="
  local s1 s2
  s1=$(find_run_dir "pt_true_joint_no_multiplane_x_big_s1_*")
  s2=$(find_run_dir "pt_true_joint_no_multiplane_x_big_s2_*")

  run_cmd "python -m src.eval \
    --ckpt '${s1}/best.pt' \
    --eval_all --compute_emd --seam_mode raw \
    --out_dir '${OUT_ROOT}/exp_b_static_x_raw/s1'"

  run_cmd "python -m src.eval \
    --ckpt '${s2}/best.pt' \
    --eval_all --compute_emd --seam_mode raw \
    --out_dir '${OUT_ROOT}/exp_b_static_x_raw/s2'"

  # Controlled RTX 3090 inference speed & VRAM benchmark for Static X (raw) vs baselines
  run_cmd "python scripts/benchmark_efficiency.py \
    --cfg cfgs/final_experiments_big/seed_0/pointtransformer_dit_baseline.yaml \
          cfgs/final_experiments_big/seed_0/pointtransformer_dit_baseline_1024.yaml \
          cfgs/final_experiments_big/seed_0/pt_true_joint_no_multiplane_x.yaml \
    --seam_mode raw \
    --out_csv '${OUT_ROOT}/exp_b_static_x_raw/efficiency_big_raw.csv' \
    --out_json '${OUT_ROOT}/exp_b_static_x_raw/efficiency_big_raw.json'"
}

# -----------------------------------------------------------------------------
# STAGE 3: Exp C — Re-evaluate converged DiT + Loss Symmetry ckpts (Bug #1 fix)
#   s0 min val_loss was ep 899 (0.1001) -> epoch_899.pt
#   s1 min val_loss was ep 799 (0.0934) -> epoch_799.pt
#   s2 min val_loss was ep 959 (0.0983) -> epoch_949.pt (closest saved 50-ep ckpt)
# -----------------------------------------------------------------------------
stage_3() {
  echo "========================================================================="
  echo " STAGE 3 (Exp C): Re-evaluate converged DiT + Loss Symmetry (Bug #1)"
  echo "========================================================================="
  local l0 l1 l2
  l0=$(find_run_dir "pointtransformer_dit_sym_loss_big_s0_*")
  l1=$(find_run_dir "pointtransformer_dit_sym_loss_big_s1_*")
  l2=$(find_run_dir "pointtransformer_dit_sym_loss_big_s2_*")

  run_cmd "python -m src.eval \
    --ckpt '${l0}/epoch_899.pt' \
    --eval_all --compute_emd \
    --out_dir '${OUT_ROOT}/exp_c_sym_loss_converged/s0'"

  run_cmd "python -m src.eval \
    --ckpt '${l1}/epoch_799.pt' \
    --eval_all --compute_emd \
    --out_dir '${OUT_ROOT}/exp_c_sym_loss_converged/s1'"

  run_cmd "python -m src.eval \
    --ckpt '${l2}/epoch_949.pt' \
    --eval_all --compute_emd \
    --out_dir '${OUT_ROOT}/exp_c_sym_loss_converged/s2'"
}

# -----------------------------------------------------------------------------
# STAGE 4: Exp D — Multi-plane Oracle-Plane Diagnostic (§1.5 Option a)
# -----------------------------------------------------------------------------
stage_4() {
  echo "========================================================================="
  echo " STAGE 4 (Exp D): Oracle-plane diagnostic on Orthogonal & Dihedral s0 (§1.5)"
  echo "========================================================================="
  local o0 d0
  o0=$(find_run_dir "pt_true_joint_relative_orthogonal_big_s0_*")
  d0=$(find_run_dir "pt_true_joint_relative_dihedral_big_s0_*")

  run_cmd "python scripts/eval_oracle_multiplane.py \
    --ckpt '${o0}/best.pt' \
    --data_root '${DATA_ROOT}' \
    --seam_mode fps \
    --out_dir '${OUT_ROOT}/exp_d_oracle_multiplane'"

  run_cmd "python scripts/eval_oracle_multiplane.py \
    --ckpt '${d0}/best.pt' \
    --data_root '${DATA_ROOT}' \
    --seam_mode fps \
    --out_dir '${OUT_ROOT}/exp_d_oracle_multiplane'"
}

# -----------------------------------------------------------------------------
# STAGE 5: Retrain + evaluate DiT + Symmetry Noise (s0, s1, s2) after Bug #2 fix
#   Note: patches `data.root_dir` into temporary cfgs under `${OUT_ROOT}/cfgs_retrain/`
#   so the repo YAMLs stay clean while pointing to `DATA_ROOT` on `relela`.
# -----------------------------------------------------------------------------
stage_5() {
  echo "========================================================================="
  echo " STAGE 5: Retrain + Eval DiT + Symmetry Noise (seeds: ${SEEDS}) (Bug #2)"
  echo "========================================================================="
  local cfg_tmp_dir="${OUT_ROOT}/cfgs_retrain"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$cfg_tmp_dir"
  fi

  for S in $SEEDS; do
    local src_cfg="cfgs/final_experiments_big/seed_${S}/pointtransformer_dit_sym_noise.yaml"
    local dst_cfg="${cfg_tmp_dir}/pointtransformer_dit_sym_noise_s${S}_fixed.yaml"
    local out_runs="${OUT_ROOT}/retrain_sym_noise_fixed"

    run_cmd "python -c \"
import yaml, pathlib
with open('${src_cfg}') as f:
    c = yaml.safe_load(f)
c['exp_name'] = 'pointtransformer_dit_sym_noise_fixed_big_s${S}'
c['data']['root_dir'] = '${DATA_ROOT}'
c['train']['out_dir'] = '${out_runs}'
pathlib.Path('${dst_cfg}').parent.mkdir(parents=True, exist_ok=True)
with open('${dst_cfg}', 'w') as f:
    yaml.safe_dump(c, f, sort_keys=False)
print('Wrote', '${dst_cfg}')
\""

    run_cmd "python -m src.train --cfg '${dst_cfg}'"

    # Locate newly created best.pt and evaluate full test set (CD + EMD + NSCD)
    run_cmd "NEW_RUN=\$(find '${out_runs}' -maxdepth 2 -type d -name 'pointtransformer_dit_sym_noise_fixed_big_s${S}_*' | sort | tail -n 1) && \
      echo '[stage 5] Evaluating' \"\$NEW_RUN\" && \
      python -m src.eval \
        --ckpt \"\${NEW_RUN}/best.pt\" \
        --eval_all --compute_emd \
        --out_dir '${OUT_ROOT}/exp_sym_noise_fixed/s${S}'"
  done
}

echo "[relela_review_v2] stage=${STAGE} | gpu=${GPU:-default} | runs_root=${RUNS_ROOT} | data_root=${DATA_ROOT} | out_root=${OUT_ROOT} | dry_run=${DRY_RUN}"

case "$STAGE" in
  0) stage_0 ;;
  1) stage_1 ;;
  2) stage_2 ;;
  3) stage_3 ;;
  4) stage_4 ;;
  5) stage_5 ;;
  eval_only)
    stage_0
    stage_1
    stage_2
    stage_3
    stage_4
    ;;
  all)
    stage_0
    stage_1
    stage_2
    stage_3
    stage_4
    stage_5
    ;;
  *)
    echo "[ERROR] Unknown --stage '${STAGE}'. Expected: 0 | 1 | 2 | 3 | 4 | 5 | eval_only | all" >&2
    exit 1
    ;;
esac

echo ""
echo "[relela_review_v2] Finished stage=${STAGE}. Results saved under: ${OUT_ROOT}/"
