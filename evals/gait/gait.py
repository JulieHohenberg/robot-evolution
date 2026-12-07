"""Measure foot timing and joint motion from walker simulation steps."""

import json
from pathlib import Path

import numpy as np

JOINTS = ("hip_1", "knee_1", "hip_2", "knee_2")
METRICS = (
    "touchdowns_per_second", "alternating_touchdowns_pct", "mean_step_interval_s",
    "mean_stride_m", "foot_1_contact_pct", "foot_2_contact_pct",
    "both_feet_contact_pct", "motor_at_limit_pct",
    *(f"{joint}_range_rad" for joint in JOINTS),
)

def gait_metrics(trace):
    """Summarize a rollout using the simulator's lower-leg contact sensors."""
    if not trace:
        return dict.fromkeys(METRICS)
    distances, angles, commands, contacts = map(np.asarray, zip(*trace))
    # count a landing only when a foot goes from off the ground to touching it
    touches = np.argwhere(contacts[1:] & ~contacts[:-1])
    intervals = np.diff(touches[:, 0])  # landings on the same step give an interval of zero
    # skip times when both feet land together when checking if they take turns
    lands_per_step = np.bincount(touches[:, 0], minlength=len(trace))
    single_landings = touches[lands_per_step[touches[:, 0]] == 1]
    alternate = np.diff(single_landings[:, 1]) != 0
    # use +1 because the landing is at the second step in each pair we compared
    strides_by_foot = []
    for foot in (0, 1):
        landing_steps = touches[touches[:, 1] == foot, 0] + 1
        strides_by_foot.append(np.diff(distances[landing_steps]))
    strides = np.concatenate(strides_by_foot)
    # the simulator runs at 50 steps per second
    return dict(zip(METRICS, (
        len(touches) * 50 / len(trace),
        float(100 * alternate.mean()) if alternate.size else None,
        float(intervals[intervals > 0].mean() / 50) if np.any(intervals > 0) else None,
        float(strides.mean()) if strides.size else None,
        *map(float, 100 * contacts.mean(axis=0)),
        float(100 * contacts.all(axis=1).mean()),
        float(100 * (np.abs(commands) >= 0.99).mean()),
        *map(float, np.ptp(angles, axis=0)),
    )))

def save_gait_report(output, replays, summary):
    """Write a portable report with synchronized replays and checkpoint curves."""
    template = Path(__file__).resolve().parents[2] / "ui" / "gait-report.html"
    data = json.dumps({"replays": replays, "summary": summary, "metrics": METRICS})
    # escape angle brackets so saved values can't end the script block
    (output / "gait-report.html").write_text(
        template.read_text().replace("GAIT_REPORT_DATA", data.replace("<", "\\u003c"))
    )
