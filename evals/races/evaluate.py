"""Race saved controllers and measure performance at saved training stages."""

import argparse
import csv
import json
import tempfile
from pathlib import Path
from statistics import mean, median
from typing import get_args

import numpy as np

from app import GRAVITY, ROOT, SEED, ModelId, load_controller, model_path, race_winners, rollout
from evals.gait.gait import METRICS, gait_metrics, save_gait_report

def save_rows(output, name, rows):
    """Write a nonempty result table with headers."""
    if rows:
        with (output / f"{name}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

def summarize(rows):
    """Summarize distance, outcomes, reward, and finish time."""
    distances = [row["distance"] for row in rows]
    # a fall or timeout still counts toward distance, but it has no finish time
    finish_times = [row["time_seconds"] for row in rows if row["status"] == "finished"]
    return {
        "trials": len(rows),
        "finishes": len(finish_times),
        "falls": sum(row["status"] == "fell" for row in rows),
        "mean_distance_m": mean(distances),
        "median_distance_m": median(distances),
        "mean_reward": mean(row["reward"] for row in rows),
        "median_finish_seconds": median(finish_times) if finish_times else "",
    }

def evaluate_races(output, seeds):
    """Race the app controllers on shared courses and tally wins."""
    models = {}
    for model in get_args(ModelId):
        path = model_path(model)
        if path is not None:
            models[model] = (path, load_controller(model, path))
    if len(models) == 0:
        raise ValueError("No saved race controllers found")
    rows, summary = [], []
    for environment in GRAVITY:
        for seed in seeds:
            racers = [rollout(environment, model, controller, seed)
                      for model, (_, controller) in models.items()]
            # split one win across tied controllers so each race counts equally
            winners = race_winners(racers)
            for row in racers:
                model = row["model"]
                path, _ = models[model]
                won = model in winners
                win_share = 0
                if won:
                    win_share = 1 / len(winners)
                rows.append({
                    "environment": environment,
                    "seed": seed,
                    "model_file": str(path.relative_to(ROOT)),
                    **row,
                    "won": won,
                    "win_share": win_share,
                })
        for model in models:
            trials = [row for row in rows if row["environment"] == environment and row["model"] == model]
            summary.append({"environment": environment, "model": model,
                            "wins_including_ties": sum(row["won"] for row in trials),
                            "win_share_pct": 100 * mean(row["win_share"] for row in trials),
                            **summarize(trials)})
        print(f"Finished {len(seeds)} races on {environment}", flush=True)
    save_rows(output, "races", rows)
    save_rows(output, "race-summary", summary)

def latest_runs():
    """Find the latest run with saved stages for each method and planet."""
    selected = {}
    # read older runs first so a newer run with saved checkpoints can replace them
    for file in sorted((ROOT / "runs").glob("*/settings.json"),
                       key=lambda path: (path.stat().st_mtime_ns, str(path))):
        settings = json.loads(file.read_text())
        algorithm = settings["algorithm"]
        pattern = "generation-*.npy" if algorithm == "genetic" else "checkpoint_*_steps.zip"
        if next(file.parent.glob(pattern), None) or (file.parent / "final-model.zip").exists():
            selected[algorithm, settings["planet"]] = file.parent
    return list(selected.values())

def evaluate_stages(output, runs, seeds):
    """Measure every saved checkpoint under both gravities."""
    rows, summary, replays = [], [], []
    for run in runs:
        settings = json.loads((run / "settings.json").read_text())
        algorithm, planet = settings["algorithm"], settings["planet"]
        model = f"{algorithm}-{planet.lower()}"
        if algorithm == "genetic":
            stages = [(int(path.stem.split("-")[1]), path) for path in run.glob("generation-*.npy")]
            unit = "generation"
        else:
            stages = [(int(path.stem.split("_")[1]), path) for path in run.glob("checkpoint_*_steps.zip")]
            unit = "training_steps"
            final = run / "final-model.zip"
            if final.is_file():
                stages.append((load_controller(model, final).num_timesteps, final))
        stages.sort()
        replay_stages = {0: "Early", len(stages) // 2: "Middle", len(stages) - 1: "Late"}
        for index, (stage, path) in enumerate(stages):
            controller = load_controller(model, path)
            for environment in GRAVITY:
                metadata = {"run": run.name, "checkpoint": path.name, "method": algorithm,
                            "trained_on": planet, "environment": environment, "stage": stage,
                            "stage_unit": unit, "reward_version": settings.get("reward_version", "unknown")}
                trials = []
                # include the practice course once and keep it out of the test averages
                for seed in dict.fromkeys([*seeds, settings["seed"]]):
                    cohort = "training_seed" if seed == settings["seed"] else "evaluation"
                    # replay the same test course at three points in training
                    replay = index in replay_stages and seed == seeds[0]
                    trace = []
                    result = rollout(environment, model, controller, seed, replay=replay, gait=trace)
                    if replay:
                        replays.append({**metadata, "seed": seed, "period": replay_stages[index],
                                        "terrain": result.pop("terrain"), "frames": result.pop("frames"),
                                        "trace": trace, "status": result["status"]})
                    trials.append({**metadata, "seed": seed, "cohort": cohort,
                                   **result, **gait_metrics(trace)})
                rows.extend(trials)
                for cohort in ("evaluation", "training_seed"):
                    group = [row for row in trials if row["cohort"] == cohort]
                    if group:
                        gait_summary = {}
                        for metric in METRICS:
                            # some attempts end before there's enough movement to measure this
                            values = [row[metric] for row in group if row[metric] is not None]
                            gait_summary[f"mean_{metric}"] = mean(values) if values else None
                        summary.append({**metadata, "cohort": cohort, **summarize(group), **gait_summary})
        print(f"Evaluated {len(stages)} stages from {run.name}", flush=True)
        save_rows(output, "checkpoint-attempts", rows)
        save_rows(output, "checkpoint-summary", summary)
    if replays:
        save_gait_report(output, replays, summary)

def main():
    """Draw distinct held-out seeds and run both evaluations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=50, help="number of seeds for final races")
    parser.add_argument("--stage-seeds", type=int, default=5, help="number of race seeds reused at each stage")
    parser.add_argument("--seed", type=int, default=2026, help="seed for drawing the evaluation courses")
    parser.add_argument("--runs", nargs="+", type=Path, help="training run directories (default: latest saved run per method and planet)")
    parser.add_argument("--stages-only", action="store_true", help="skip final-model races")
    args = parser.parse_args()
    if not 1 <= args.stage_seeds <= args.seeds or args.seed < 0:
        parser.error("require 1 <= stage-seeds <= seeds and a nonnegative seed")
    runs = args.runs if args.runs is not None else latest_runs()
    # keep practice courses out of the test set
    excluded = {SEED}
    for run in runs:
        settings = json.loads((run / "settings.json").read_text())
        excluded.add(settings["seed"])
    rng = np.random.default_rng(args.seed)
    courses = []
    seen = excluded.copy()  # skip practice seeds and avoid drawing the same test course twice
    while len(courses) < args.seeds:
        seed = int(rng.integers(0, 2**32))
        if seed not in seen:
            courses.append(seed)
            seen.add(seed)
    (ROOT / "evals").mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="evaluation-", dir=ROOT / "evals"))
    print(f"Writing results to {output}", flush=True)
    if not args.stages_only:
        evaluate_races(output, courses)
    # every checkpoint gets the same first few courses from the race list
    evaluate_stages(output, runs, courses[:args.stage_seeds])

if __name__ == "__main__":
    main()
