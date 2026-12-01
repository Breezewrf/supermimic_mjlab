"""Compare offline contact labels and plot the evidence on representative clips.

Counts describe changes between labelers, not accuracy against ground truth.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from extract_motionbrick_states import ROOT, atomic_json
from tqdm import tqdm


def plot_examples(old, new, output, names):
  os.environ.setdefault("MPLCONFIGDIR", "/tmp/motionbrick_matplotlib")
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(
    len(names),
    4,
    figsize=(21, 3.1 * len(names)),
    squeeze=False,
    constrained_layout=True,
  )
  for row, name in enumerate(names):
    with (
      np.load(new / "clips" / f"{name}.npz", allow_pickle=False) as current,
      np.load(old / "clips" / f"{name}.npz", allow_pickle=False) as previous,
    ):
      t = current["time_s"]
      keep = (t >= 2) & (t <= 6)
      for foot, color in enumerate(("tab:blue", "tab:orange")):
        label = ("L", "R")[foot]
        axes[row, 0].plot(
          t[keep],
          current["foot_relative_height"][keep, foot] * 1000,
          color=color,
          label=label,
        )
        axes[row, 0].axhline(
          current["foot_relative_enter_height"][foot] * 1000,
          color=color,
          ls="--",
          lw=0.7,
        )
        axes[row, 0].axhline(
          current["foot_relative_leave_height"][foot] * 1000,
          color=color,
          ls=":",
          lw=0.7,
        )
        axes[row, 1].plot(
          t[keep], current["foot_speed_smoothed"][keep, foot], color=color, label=label
        )
        axes[row, 1].axhline(
          current["foot_speed_enter"][foot], color=color, ls="--", lw=0.7
        )
        axes[row, 1].axhline(
          current["foot_speed_leave"][foot], color=color, ls=":", lw=0.7
        )
        axes[row, 2].plot(
          t[keep], current["foot_height_velocity"][keep, foot], color=color, label=label
        )
        axes[row, 2].axhline(
          current["foot_settle_vertical_speed"][foot], color=color, ls="--", lw=0.7
        )
        axes[row, 2].axhline(
          -current["foot_settle_vertical_speed"][foot], color=color, ls="--", lw=0.7
        )
        for offset, data, method, style in (
          (3 - foot, previous, "old", ":"),
          (1 - foot, current, "new", "-"),
        ):
          axes[row, 3].step(
            t[keep],
            offset + 0.7 * data["contact"][keep, foot],
            where="post",
            color=color,
            ls=style,
            label=f"{method} {label}",
          )
      axes[row, 0].set_title(name, fontsize=9)
      for col, ylabel in enumerate(
        (
          "Relative sole height (mm)",
          "Horizontal speed (m/s)",
          "Height derivative (m/s)",
          "Old / new contact",
        )
      ):
        axes[row, col].set(xlabel="Time (s)", ylabel=ylabel)
        axes[row, col].grid(alpha=0.2)
      axes[row, 3].set_yticks(
        [0.35, 1.35, 2.35, 3.35], ["new R", "new L", "old R", "old L"]
      )
  for col in range(3):
    axes[0, col].legend(fontsize=8)
  fig.suptitle(
    "Contact inference: relative height + horizontal speed + height derivative\nCandidate labels; no force ground truth. Dashed = support limit, dotted = swing limit."
  )
  fig.savefig(output, dpi=120)
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--old", type=Path, default=ROOT / "outputs/motionbrick_joint_states"
  )
  parser.add_argument(
    "--new", type=Path, default=ROOT / "outputs/motionbrick_joint_states_combined"
  )
  parser.add_argument("--plot", action="store_true")
  args = parser.parse_args()
  old = json.loads((args.old / "manifest.json").read_text())
  new = json.loads((args.new / "manifest.json").read_text())
  if not old["last_run_complete"] or not new["last_run_complete"]:
    parser.error("Both exports must have completed")
  if set(old["clips"]) != set(new["clips"]):
    parser.error("Comparison requires identical clip sets")
  names = sorted(new["clips"])
  verify_names = {
    names[i]
    for i in np.unique(np.linspace(0, len(names) - 1, min(12, len(names)), dtype=int))
  }
  verify_names.add("locomotion_vx_-0.2_vy_-0.2")
  rows, changed_frames, total_frames = [], 0, 0
  for name in tqdm(names, desc="Compare contact labels", mininterval=2):
    a, b = old["clips"][name], new["clips"][name]
    with (
      np.load(args.old / a["file"], allow_pickle=False) as previous,
      np.load(args.new / b["file"], allow_pickle=False) as current,
    ):
      original, contact = previous["contact"], current["contact"]
      if original.shape != contact.shape or float(previous["fps"]) != float(
        current["fps"]
      ):
        raise ValueError(f"Frame alignment mismatch: {name}")
      frames, feet, kind = (
        current["event_frame"],
        current["event_foot"],
        current["event_kind"],
      )
      expected_frames, expected_feet = np.nonzero(
        np.diff(contact.astype(np.int8), axis=0)
      )
      np.testing.assert_array_equal(frames, expected_frames + 1)
      np.testing.assert_array_equal(feet, expected_feet)
      np.testing.assert_array_equal(kind, np.where(contact[frames, feet], 1, -1))
      # Check every contact/event pair; sample full-body arrays to keep IO small.
      if name in verify_names:
        for key in (
          "joint_names",
          "joint_pos",
          "joint_vel",
          "root_pose",
          "root_velocity",
          "command",
          "foot_height",
          "foot_point_velocity",
        ):
          np.testing.assert_array_equal(current[key], previous[key])
        for key in ("joint_pos", "joint_vel"):
          np.testing.assert_array_equal(current[f"event_{key}"], current[key][frames])
        window, valid = current["event_window_frame"], current["event_window_valid"]
        if not (
          (window[~valid] == -1).all()
          and ((window[valid] >= 0) & (window[valid] < len(contact))).all()
        ):
          raise ValueError(f"Invalid event windows: {name}")
        np.testing.assert_array_equal(window[:, window.shape[1] // 2], frames)
      disagreement = int(np.count_nonzero(original != contact))
      changed_frames += disagreement
      total_frames += contact.size
      rows.append(
        {
          "name": name,
          "old_touchdowns": a["touchdowns"],
          "new_touchdowns": b["touchdowns"],
          "old_contact_fraction": a["contact_fraction"],
          "new_contact_fraction": b["contact_fraction"],
          "new_both_air_fraction": b["both_air_fraction"],
          "new_ambiguous_fraction": b["ambiguous_fraction"],
          "label_disagreement_fraction": disagreement / contact.size,
          "recovered_previous_no_transitions": bool(
            a["no_transitions_with_nonzero_command"] and b["touchdowns"] > 0
          ),
        }
      )
  unresolved = [
    n for n in names if new["clips"][n]["no_transitions_with_nonzero_command"]
  ]
  report = {
    "old": str(args.old.resolve()),
    "new": str(args.new.resolve()),
    "semantics": "label changes, not accuracy against ground truth",
    "clips": len(names),
    "full_body_verified_clips": sorted(verify_names & set(names)),
    "all_event_indices_verified": True,
    "old_touchdowns": sum(r["old_touchdowns"] for r in rows),
    "new_touchdowns": sum(r["new_touchdowns"] for r in rows),
    "old_nonzero_without_transitions": sum(
      old["clips"][n]["no_transitions_with_nonzero_command"] for n in names
    ),
    "new_nonzero_without_transitions": len(unresolved),
    "previous_no_transitions_with_new_touchdowns": sum(
      r["recovered_previous_no_transitions"] for r in rows
    ),
    "new_unresolved_names": unresolved,
    "label_disagreement_fraction": changed_frames / total_frames,
    "details": rows,
  }
  folder = args.new / "diagnostics"
  folder.mkdir(exist_ok=True)
  atomic_json(folder / "comparison.json", report)
  if args.plot:
    examples = [
      "locomotion_vx_0_vy_0",
      "locomotion_vx_-0.2_vy_-0.2",
      "locomotion_vx_1_vy_0",
      "locomotion_vx_2_vy_0",
      "locomotion_vx_0_vy_1",
      "locomotion_vx_1_vy_0_yaw_rate_0.5",
    ]
    plot_examples(
      args.old,
      args.new,
      folder / "contact_comparison.png",
      [n for n in examples if n in names],
    )
  print(
    json.dumps(
      {
        key: value
        for key, value in report.items()
        if key not in ("details", "new_unresolved_names", "full_body_verified_clips")
      },
      indent=2,
    )
  )


if __name__ == "__main__":
  main()
