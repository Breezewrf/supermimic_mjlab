#!/usr/bin/env bash
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  echo "Run this launcher with bash: bash ${BASH_SOURCE[0]} motionbrick180 frozen cuda:0" >&2
  return 2
fi
set -euo pipefail

usage() {
  cat <<EOF
Usage: bash $0 DATASET MODE [DEVICE] [OUTPUT] [OPTIONS]
  DATASET: bones | lafan | motionbrick180
  MODE: frozen | online
Options:
  --stand-still-reference motionbrick|unitree  (default: motionbrick)
  --stand-still-weight VALUE                  (default: -1.0; 0 disables)
  --self-collisions | --no-self-collisions     (default: disabled)
  --self-collision-weight VALUE               (default: -1.0; 0 disables penalty)
  --actor-checkpoint PATH
  --world-checkpoint PATH
  --stage joint|velocity                     (default: joint; velocity requires online mode and uses no motion files)
  --iterations N                             (default: 5000)
  --curriculum-steps N                        (default: VelocityConfig)
  --checkpoint-interval N                    (default: 1000)
  --variable-posture-table PATH              (optional; enables variable_posture)
  --variable-posture-weight VALUE            (default: 1.0 when table is set)
  --variable-posture-upper-min VALUE         (shoulders, elbows, waist yaw/roll, default: global floor)
  --variable-posture-min-std VALUE           (default: 0.05 rad)
  --gait-phase-table PATH                    (optional; enables phase obs + feet_gait)
  --feet-gait-weight VALUE                   (default: 0.5 when gait table is set)
  --dry-run                                  Show configuration without training
EOF
}
reference=motionbrick
stand_weight=-1.0
collision=--no-self-collisions
collision_name=off
collision_weight=-1.0
actor_checkpoint=
world_checkpoint=
dry_run=false
stage=joint
iterations=5000
curriculum_steps=
checkpoint_interval=1000
variable_posture_table=
variable_posture_weight=
variable_posture_min_std=
variable_posture_upper_min=
gait_phase_table=
feet_gait_weight=
positional=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stand-still-reference|--stand-still-weight|--self-collision-weight|--actor-checkpoint|--world-checkpoint|--stage|--iterations|--curriculum-steps|--checkpoint-interval|--variable-posture-table|--variable-posture-weight|--variable-posture-min-std|--variable-posture-upper-min|--gait-phase-table|--feet-gait-weight)
      if [[ $# -lt 2 || -z "$2" ]]; then echo "Missing value for $1" >&2; exit 2; fi
      case "$1" in
        --stand-still-reference) reference=$2 ;;
        --stand-still-weight) stand_weight=$2 ;;
        --self-collision-weight) collision_weight=$2 ;;
        --actor-checkpoint) actor_checkpoint=$2 ;;
        --world-checkpoint) world_checkpoint=$2 ;;
        --stage) stage=$2 ;;
        --iterations) iterations=$2 ;;
        --curriculum-steps) curriculum_steps=$2 ;;
        --checkpoint-interval) checkpoint_interval=$2 ;;
        --variable-posture-table) variable_posture_table=$2 ;;
        --variable-posture-weight) variable_posture_weight=$2 ;;
        --variable-posture-upper-min) variable_posture_upper_min=$2 ;;
        --variable-posture-min-std) variable_posture_min_std=$2 ;;
        --gait-phase-table) gait_phase_table=$2 ;;
        --feet-gait-weight) feet_gait_weight=$2 ;;
      esac
      shift 2 ;;
    --self-collisions) collision=--self-collisions; collision_name=on; shift ;;
    --no-self-collisions) collision=--no-self-collisions; collision_name=off; shift ;;
    --dry-run) dry_run=true; shift ;;
    -h|--help) usage; exit 0 ;;
    --*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) positional+=("$1"); shift ;;
  esac
done
if [[ ${#positional[@]} -lt 2 || ${#positional[@]} -gt 4 ]]; then usage >&2; exit 2; fi
case "$reference" in motionbrick|unitree) ;; *) echo "Choose motionbrick or unitree for stand-still reference" >&2; exit 2 ;; esac
dataset=${positional[0]}
mode=${positional[1]}
device=${positional[2]:-cuda:0}
inputs=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$inputs
while [[ ! -f "$repo/scripts/train_velocity.py" || ! -d "$repo/src/tasks/supermimic" ]]; do
  if [[ "$repo" == / ]]; then
    echo "Cannot find the SuperMimic repository above $inputs" >&2
    exit 1
  fi
  repo=$(dirname -- "$repo")
done
cd -- "$repo"

case "$mode" in
  frozen) freeze=--freeze-world-model ;;
  online) freeze=--no-freeze-world-model ;;
  *) echo "Choose frozen or online" >&2; exit 2 ;;
esac
case "$stage" in
  joint) ;;
  velocity)
    if [[ "$mode" != online ]]; then echo "--stage velocity requires online mode" >&2; exit 2; fi ;;
  *) echo "Choose joint or velocity for --stage" >&2; exit 2 ;;
esac

root=outputs/velocity/g1-29dof
pretrained=outputs/supermimic/bones_seed_10k_womoanorib
storage=full
initial_evaluation_steps=250
case "$dataset" in
  bones)
    manifest=src/assets/motions/bone-seed-unisupermimic/manifest.json
    output="$root/bones_seed_10k_add_motion"
    if [[ "$mode" == frozen ]]; then
      output="$root/bones_seed_10k_frozen_add_motion"
    fi
    ;;
  lafan)
    manifest=src/assets/motions/g1/lafan1_npz/manifest.json
    output="$root/lafan1_bones_init_$mode"
    ;;
  motionbrick180)
    manifest=src/assets/motions/g1/MotionBrick_180/npz/manifest.json
    output="$root/motionbrick180_bones_init_$mode"
    storage=compact
    initial_evaluation_steps=0
    ;;
  *) echo "Choose bones, lafan or motionbrick180" >&2; exit 2 ;;
esac
actor_checkpoint=${actor_checkpoint:-$pretrained/policy_best.pt}
world_checkpoint=${world_checkpoint:-$pretrained/world_model_best.pt}
if [[ -n "$variable_posture_table" ]]; then
  variable_posture_weight=${variable_posture_weight:-1.0}
  variable_posture_min_std=${variable_posture_min_std:-0.05}
elif [[ -n "$variable_posture_weight" || -n "$variable_posture_min_std" || -n "$variable_posture_upper_min" ]]; then
  echo "Variable posture options require --variable-posture-table" >&2
  exit 2
fi
if [[ -n "$gait_phase_table" ]]; then
  feet_gait_weight=${feet_gait_weight:-0.5}
elif [[ -n "$feet_gait_weight" ]]; then
  echo "--feet-gait-weight requires --gait-phase-table" >&2
  exit 2
fi
output="${output}_stand-${reference}-w${stand_weight}_collision-${collision_name}-w${collision_weight}"
num_envs=4096
policy_batch_size=4096
wm_batch_size=2048
if [[ "$stage" == velocity ]]; then
  output="${output}_velocity_only"
  policy_batch_size=2048
  wm_batch_size=1024
  initial_evaluation_steps=0
fi
if [[ -n "$variable_posture_table" ]]; then
  output="${output}_vp-w${variable_posture_weight}"
fi
if [[ -n "$gait_phase_table" ]]; then
  output="${output}_gait-w${feet_gait_weight}"
fi
output=${positional[3]:-$output}

if [[ ! -x .venv/bin/python ]]; then
  echo "Python is missing or not executable: $repo/.venv/bin/python" >&2
  exit 1
fi

curriculum_steps=$(.venv/bin/python -B - "$stand_weight" "$collision_weight" "$mode" "$collision_name" "$world_checkpoint" "$dry_run" "$iterations" "$curriculum_steps" "$checkpoint_interval" "$variable_posture_table" "$variable_posture_weight" "$variable_posture_min_std" "$gait_phase_table" "$feet_gait_weight" "$variable_posture_upper_min" <<'CHECK'
import math
import sys
from pathlib import Path
for value in sys.argv[1:3]:
    try:
        valid = math.isfinite(float(value)) and float(value) <= 0
    except ValueError:
        valid = False
    if not valid:
        raise SystemExit(f"Penalty weights must be finite and nonpositive: {value}")
mode, collision, world, dry = sys.argv[3:7]
from src.tasks.supermimic.config.velocity_cfg import VelocityConfig
curriculum = sys.argv[8] or str(VelocityConfig().curriculum_steps)
for label, value, minimum in (("iterations", sys.argv[7], 1), ("curriculum_steps", curriculum, 0), ("checkpoint_interval", sys.argv[9], 1)):
    if not value.isdecimal() or int(value) < minimum:
        raise SystemExit(f"Invalid {label}: {value}")
vp_table, vp_weight, vp_min_std = sys.argv[10:13]
if vp_table:
    try:
        w = float(vp_weight)
        s = float(vp_min_std)
        if sys.argv[15]:
            VelocityConfig(variable_posture_upper_min=float(sys.argv[15]))
    except ValueError as exc:
        raise SystemExit(f"Invalid variable_posture parameters: {exc}")
    if not math.isfinite(w) or w < 0:
        raise SystemExit(f"variable_posture weight must be finite and nonnegative: {vp_weight}")
    if not math.isfinite(s) or s <= 0:
        raise SystemExit(f"variable_posture min_std must be positive and finite: {vp_min_std}")
    if dry != "true" and not Path(vp_table).is_file():
        raise SystemExit(f"Variable posture table not found: {vp_table}")
gait_table, gait_weight = sys.argv[13:15]
if gait_table:
    try:
        gw = float(gait_weight)
    except ValueError as exc:
        raise SystemExit(f"Invalid feet_gait weight: {exc}")
    if not math.isfinite(gw) or gw < 0:
        raise SystemExit(f"feet_gait weight must be finite and nonnegative: {gait_weight}")
    if dry != "true" and not Path(gait_table).is_file():
        raise SystemExit(f"Gait phase table not found: {gait_table}")
print(int(curriculum))
if mode == "frozen" and collision == "on" and dry != "true":
    import torch
    checkpoint = torch.load(Path(world), map_location="cpu", weights_only=True, mmap=True)
    if not checkpoint.get("simulation", {}).get("self_collisions", False):
        raise SystemExit("Frozen + self-collisions requires an adapted collision world checkpoint. Use online mode first, or pass --world-checkpoint with adapted weights.")
CHECK
)
if [[ ${#positional[@]} -lt 4 ]]; then
  output="${output}_iters${iterations}_curriculum${curriculum_steps}"
fi

motion_args=()
clip_args=()
if [[ "$stage" == joint ]]; then
  scratch=$(mktemp -d /tmp/supermimic-velocity-clips.XXXXXX)
  trap 'rm -rf "$scratch"' EXIT

  .venv/bin/python -B - "$manifest" "$inputs/manifest_reviewed.json" "$dataset" "$scratch/clips.txt" <<'PY'
import json
import re
import sys
from pathlib import Path

manifest, reviewed_path = map(Path, sys.argv[1:3])
dataset, output = sys.argv[3:]
data = json.loads(manifest.read_text())
if data.get("schema_version") != 1 or data.get("fps") != 50 or data.get("quaternion_order") != "wxyz":
    raise SystemExit(f"Expected a schema 1, 50 Hz, wxyz manifest: {manifest}")
entries = {row["file"]: row["frames"] for row in data["clips"]}
if dataset == "bones":
    reviewed = json.loads(reviewed_path.read_text())
    if reviewed["robot"] != "g1_29dof" or not reviewed["clips"]:
        raise SystemExit("Expected reviewed G1 29DoF clips")
    for row in reviewed["clips"]:
        if entries.get(row["file"]) != row["frames"]:
            raise SystemExit(f"Reviewed clip differs from the dataset: {row['file']}")
    files = [
        "g1/npz/210531/walk_forward_amateur_001__A001.npz",
        "g1/npz/220713/jog_forward_loop_001__A021.npz",
        "g1/npz/230417/run_loop_180_R_003__A326.npz",
    ]
    files.extend(row["file"] for row in reviewed["clips"])
elif dataset == "lafan":
    files = [name for name in entries if re.fullmatch(
        r"(?:walk|run|sprint)\d+_subject\d+\.npz", name
    )]
else:
    files = list(entries)
files = list(dict.fromkeys(files))
if not files:
    raise SystemExit(f"No clips selected from {manifest}")
for name in files:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or path.suffix != ".npz":
        raise SystemExit(f"Expected a relative NPZ path: {name}")
    if name not in entries or not (manifest.parent / path).is_file():
        raise SystemExit(f"Selected motion is missing: {name}")
Path(output).write_text(
    "\n".join(Path(name).with_suffix("").as_posix() for name in files) + "\n"
)
print(f"{dataset}: {len(files)} reference clips", flush=True)
PY
  mapfile -t clips < "$scratch/clips.txt"
  motion_args=(--manifest "$manifest" --motion-storage "$storage")
  clip_args=(--clips "${clips[@]}")
else
  echo 'Motion library: disabled | Commands: standing and random | Reset: default standing pose'
fi

command=(.venv/bin/python scripts/train_velocity.py \
  --robot g1_29dof --device "$device" --seed 0 --stage "$stage" \
  "$collision" --self-collision-weight "$collision_weight" \
  "$freeze" --iterations "$iterations" --curriculum-steps "$curriculum_steps" \
  --actor-checkpoint "$actor_checkpoint" \
  --world-checkpoint "$world_checkpoint" \
  "${motion_args[@]}" \
  --num-envs "$num_envs" --policy-batch-size "$policy_batch_size" --wm-batch-size "$wm_batch_size" \
  --capacity 1000 --warmup-steps 32 --collect-steps 5 --updates-per-collect 2 \
  --wm-batches 10 --horizon 32 --critic-epochs 5 --critic-minibatches 4 \
  --learning-rate 0.0002 --stand-still-reference "$reference" --stand-still-weight "$stand_weight" \
  --initial-evaluation-steps "$initial_evaluation_steps" \
  --no-compile --checkpoint-interval "$checkpoint_interval" --output "$output" --tensorboard
)
if [[ -n "$variable_posture_table" ]]; then
  command+=(
    --variable-posture-table "$variable_posture_table"
    --variable-posture-weight "$variable_posture_weight"
    --variable-posture-min-std "$variable_posture_min_std"
  )
  if [[ -n "$variable_posture_upper_min" ]]; then
    command+=(--variable-posture-upper-min "$variable_posture_upper_min")
  fi
fi
if [[ -n "$gait_phase_table" ]]; then
  command+=(
    --gait-phase-table "$gait_phase_table"
    --feet-gait-weight "$feet_gait_weight"
  )
fi
printf 'Stand-still: reference=%s weight=%s | Self-collisions: %s weight=%s | World: %s\n' "$reference" "$stand_weight" "$collision_name" "$collision_weight" "$mode"
if [[ -n "$variable_posture_table" ]]; then
  printf 'Variable-posture: ON table=%s weight=%s min_std=%s upper_min=%s\n' "$variable_posture_table" "$variable_posture_weight" "$variable_posture_min_std" "${variable_posture_upper_min:-global}"
else
  printf 'Variable-posture: OFF\n'
fi
if [[ -n "$gait_phase_table" ]]; then
  printf 'Gait-phase: ON table=%s feet_gait_weight=%s\n' "$gait_phase_table" "$feet_gait_weight"
else
  printf 'Gait-phase: OFF\n'
fi
printf 'Schedule: iterations=%s curriculum_steps=%s checkpoint_interval=%s\n' "$iterations" "$curriculum_steps" "$checkpoint_interval"
printf 'Output: %s\n' "$output"
if [[ "$dry_run" == true ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
  if [[ "$stage" == joint ]]; then
    printf 'Clips: %s selected from %s (passed through --clips)\n' "${#clips[@]}" "$manifest"
  fi
  if [[ "$mode" == frozen && "$collision_name" == on ]]; then
    echo "Requires --world-checkpoint trained with self-collisions; checked when training starts."
  fi
  exit 0
fi
"${command[@]}" "${clip_args[@]}"
