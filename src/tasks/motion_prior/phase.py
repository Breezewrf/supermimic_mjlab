"""Offline touchdown-linear phase labels. Never consumed as network inputs."""

from itertools import pairwise

import numpy as np

PHASE_SCHEMA = "td_linear_v1"


def phase_targets(
  contact, frames, feet, kinds, fps, valid, standing, min_stride_s=0.3, max_stride_s=3.0
):
  phase = np.zeros(contact.shape, dtype=np.float32)
  mask = np.zeros(contact.shape, dtype=bool)
  report = {
    "accepted_cycles": 0,
    "rejected_duration": 0,
    "rejected_order": 0,
    "rejected_quality": 0,
    "period_s": [],
    "duty": [],
  }
  for foot in range(2):
    events = frames[feet == foot]
    event_kinds = kinds[feet == foot]
    touchdown_ids = np.flatnonzero(event_kinds == 1)
    # Adjacent touchdown candidates only: an invalid cycle is never bridged.
    for a, b in pairwise(touchdown_ids):
      start, stop = int(events[a]), int(events[b])
      duration = (stop - start) / fps
      if not min_stride_s <= duration <= max_stride_s:
        report["rejected_duration"] += 1
        continue
      if b != a + 2 or event_kinds[a + 1] != -1 or not start < events[a + 1] < stop:
        report["rejected_order"] += 1
        continue
      liftoff = int(events[a + 1])
      if not valid[[start, liftoff, stop], foot].all():
        report["rejected_quality"] += 1
        continue
      phase[start:stop, foot] = np.arange(stop - start) / (stop - start)
      mask[start:stop, foot] = valid[start:stop, foot] & ~standing[start:stop]
      report["accepted_cycles"] += 1
      report["period_s"].append(float(duration))
      report["duty"].append(float((liftoff - start) / (stop - start)))
  report["valid_fraction_per_foot"] = mask.mean(axis=0).tolist()
  report["standing_fraction"] = float(standing.mean())
  for key in ("period_s", "duty"):
    values = report[key]
    report[key] = (
      {"min": min(values), "median": float(np.median(values)), "max": max(values)}
      if values
      else None
    )
  return phase, mask, report


def cache_report(cache, *, plot=False):
  """Small reproducible coverage report; all plots use masked offline labels."""
  import json
  from pathlib import Path

  from .prepare import write_json

  cache = Path(cache)
  metadata = json.loads((cache / "metadata.json").read_text())
  spec = metadata["specification"]
  if not metadata["complete"] or spec.get("phase_schema") != PHASE_SCHEMA:
    raise ValueError("Expected a complete phase cache")
  reports = {name: row["phase"] for name, row in metadata["quality"].items()}
  clips = spec["clips"]
  total = sum(c["frames"] for c in clips)
  report = {
    "phase_schema": PHASE_SCHEMA,
    "clips": len(clips),
    "frames": total,
    "label_semantics": "kinematic candidates; no contact force ground truth",
    "cycle_counts": {
      k: sum(r[k] for r in reports.values())
      for k in (
        "accepted_cycles",
        "rejected_duration",
        "rejected_order",
        "rejected_quality",
      )
    },
    "valid_fraction_per_foot": [
      sum(c["frames"] * reports[c["name"]]["valid_fraction_per_foot"][i] for c in clips)
      / total
      for i in range(2)
    ],
    "per_command": [
      {"name": c["name"], "command": c["command"], **reports[c["name"]]} for c in clips
    ],
  }
  folder = cache / "diagnostics"
  folder.mkdir(exist_ok=True)
  write_json(folder / "phase_report.json", report)
  if plot:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    phase = np.load(cache / "gait_phase.npy", mmap_mode="r")
    valid = np.load(cache / "gait_phase_valid.npy", mmap_mode="r")
    contact = np.load(cache / "contact.npy", mmap_mode="r")
    selected = np.linspace(0, len(clips) - 1, min(6, len(clips)), dtype=int)
    fig, axes = plt.subplots(
      len(selected),
      2,
      figsize=(13, 2.5 * len(selected)),
      squeeze=False,
      constrained_layout=True,
    )
    for row, index in enumerate(selected):
      clip = clips[index]
      section = slice(
        clip["offset"], clip["offset"] + min(clip["frames"], round(8 * spec["fps"]))
      )
      times = np.arange(section.stop - section.start) / spec["fps"]
      for foot, ax in enumerate(axes[row]):
        ax.step(
          times,
          contact[section, foot],
          color="gray",
          alpha=0.6,
          label="Contact",
          where="post",
        )
        ax.plot(
          times,
          np.where(valid[section, foot], phase[section, foot], np.nan),
          color="tab:blue",
          label="Valid phase",
        )
        ax.set(
          title=f"{clip['name']} / {('L', 'R')[foot]}",
          xlabel="Time (s)",
          ylim=(-0.05, 1.05),
        )
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.savefig(folder / "phase_examples.png", dpi=140)
    plt.close(fig)
  return report


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--cache", required=True)
  parser.add_argument("--plot", action="store_true")
  args = parser.parse_args()
  report = cache_report(args.cache, plot=args.plot)
  print({k: v for k, v in report.items() if k != "per_command"})
