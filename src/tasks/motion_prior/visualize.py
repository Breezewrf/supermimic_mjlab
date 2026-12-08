"""Plot saved predictions alongside their exact evaluation targets."""

import argparse
import os
from pathlib import Path

import numpy as np


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--predictions", type=Path, required=True)
  parser.add_argument("--output", type=Path)
  parser.add_argument("--example", type=int, default=0)
  args = parser.parse_args()
  os.environ.setdefault("MPLCONFIGDIR", "/tmp/motion_prior_matplotlib")
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  with np.load(args.predictions, allow_pickle=False) as data:
    if not 0 <= args.example < len(data["anchor_frame"]):
      parser.error("Example index out of range")
    i, times = args.example, data["future_times"]
    names = data["joint_names"].tolist()
    preferred = (
      "left_hip_pitch_joint",
      "right_hip_pitch_joint",
      "left_knee_joint",
      "right_knee_joint",
      "waist_yaw_joint",
      "left_shoulder_pitch_joint",
    )
    selected = [names.index(n) for n in preferred if n in names]
    if not selected:
      selected = list(range(min(6, len(names))))
    has_phase = "pred_gait_phase_vec" in data
    fig, axes = plt.subplots(
      5 if has_phase else 4,
      2,
      figsize=(12, 14 if has_phase else 11),
      constrained_layout=True,
    )
    for ax, joint in zip(axes[:3].flat, selected):
      ax.plot(
        times, data["true_joint_pos"][i, :, joint], label="Reference", color="black"
      )
      ax.plot(times, data["pred_joint_pos"][i, :, joint], label="MLP", color="tab:blue")
      if "input_joint_pos" in data:
        ax.axhline(
          data["input_joint_pos"][i, joint],
          color="gray",
          ls=":",
          label="Copy current pose",
        )
      ax.set(title=names[joint], xlabel="Future time (s)", ylabel="Joint angle (rad)")
      ax.grid(alpha=0.2)
    if has_phase:
      phase_times = np.r_[0.0, times]
      for foot, ax in enumerate(axes[4]):
        predicted = data["pred_gait_phase_vec"][i, :, foot]
        target = data["true_gait_phase_vec"][i, :, foot]
        valid = data["true_gait_phase_valid"][i, :, foot]
        reference = np.arctan2(target[:, 0], target[:, 1]) / (2 * np.pi) % 1
        inferred = np.arctan2(predicted[:, 0], predicted[:, 1]) / (2 * np.pi) % 1
        ax.plot(
          phase_times,
          np.where(valid, reference, np.nan),
          color="black",
          label="Valid reference phase",
        )
        ax.plot(
          phase_times,
          inferred,
          color="tab:blue",
          label="Predicted angle (undefined at zero norm)",
        )
        ax.plot(
          phase_times,
          np.linalg.norm(predicted, axis=-1),
          color="tab:orange",
          ls="--",
          label="Predicted vector norm",
        )
        ax.set(
          title=f"{('Left', 'Right')[foot]} phase",
          xlabel="Future time (s)",
          ylabel="Cycles / norm",
        )
        ax.grid(alpha=0.2)
      axes[4, 0].legend(fontsize=7)
    for foot, ax in enumerate(axes[3]):
      logits = data["pred_contact_logits"][i, :, foot]
      probability = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
      ax.step(
        times,
        data["true_contact"][i, :, foot],
        where="post",
        color="black",
        label="Reference contact",
      )
      ax.plot(times, probability, label="MLP contact probability")
      invalid = ~data["true_contact_mask"][i, :, foot]
      ax.scatter(
        times[invalid],
        np.full(int(invalid.sum()), -0.1),
        marker="x",
        color="gray",
        label="Masked label",
      )
      if data["true_time_mask"][i, foot]:
        ax.axvline(
          data["true_time"][i, foot],
          color="black",
          ls=":",
          label="Reference next touchdown",
        )
      ax.axvline(
        data["pred_time"][i, foot],
        color="tab:blue",
        ls="--",
        label="MLP next touchdown",
      )
      target_logit = float(data["pred_target_logits"][i, foot])
      target_probability = 1 / (1 + np.exp(-np.clip(target_logit, -50, 50)))
      label_status = (
        "valid time label"
        if data["true_time_mask"][i, foot]
        else "time label masked/absent"
      )
      ax.set(
        title=f"{('Left', 'Right')[foot]}: {label_status}; predicted target p={target_probability:.2f}",
        xlabel="Future time (s)",
        ylabel="Contact probability",
        ylim=(-0.15, 1.1),
        xlim=(0, times[-1]),
      )
      ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    axes[3, 0].legend(fontsize=7, loc="lower right")
    command = ", ".join(f"{float(value):.3g}" for value in data["true_command"][i])
    name = str(data["clip_name"][i]) if "clip_name" in data else ""
    fig.suptitle(
      f"{name}; anchor {int(data['anchor_frame'][i])}; command=[{command}]\nReference contacts are kinematic candidate labels"
    )
    output = args.output or args.predictions.with_suffix(".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
  main()
