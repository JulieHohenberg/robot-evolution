# Evaluate controllers

## How I tested the walkers

I drew 50 distinct course seeds at random, leaving out the training seeds. A seed recreates a course. The draw uses seed `2026` by default so it can be repeated. All four saved controllers raced on the same 50 courses under both Earth and Moon gravity.

The finish line is about 84 meters from the start, and the fastest finisher wins. If nobody finishes, the walker that ends furthest forward wins, and tied winners split the credit for one win.

For the checkpoint tests, I reused the first five of the 50 held-out seeds for every checkpoint under both gravities. I also tested each run on its original practice course.

## Where to find the results

The HTML reports open directly in a browser. The notebook reads the saved race and checkpoint CSVs in the folders below. Its training reward plots use the four matching training logs in runs/.

### evals/races/

- evaluate.py runs the saved-controller races and tests training checkpoints.
- races.csv records each controller's distance and outcome on each race course.
- race-summary.csv compares wins, finishes, and falls by controller and test planet.
- visualizations.ipynb plots race results from this folder and checkpoint results from the gait folder.

### evals/gait/

- checkpoint-attempts.csv records each checkpoint test, including distance, reward, time, outcome, and gait measurements.
- checkpoint-summary.csv groups those attempts by training run, checkpoint, test planet, and course group. The evaluation rows count finishes and falls and average distance across all five held-out courses, including falls and time limits. The training_seed rows summarize the practice course separately.
- gait.py measures leg movement from each attempt and builds the full gait report.
- compare_gait.py builds the side-by-side report from the full gait report.
- gait-report.html shows early, middle, and late checkpoints on one shared held-out course, with joint angles, motor commands, foot contact, and plots across training.
- gait-comparison.html puts selected replays side by side to show how training, gravity, and method change the way the walkers move.
- ppo-walking-patterns.html shows both final PPO walkers on the same course under their training gravity and compares foot contact, stride length, and finishes across the last four checkpoints.

I made the HTML reports in collaboration with OpenAI's GPT-6.1 Terra.

**Gait** means how the robot walks. A **touchdown** is when a foot lands. **Alternation** measures how often the feet take turns landing, and **stride length** measures how far the body moves between two landings of the same foot. Contact percentages show how much time the feet spent on the ground. Joint range is the difference between the largest and smallest angle. Motor commands with a magnitude of 0.99 or more count as near the limit. Gait averages use attempts with enough data to measure the metric.

## What I found

These tables use the held-out rows from the gait sweep's [checkpoint-summary.csv](../evals/gait/checkpoint-summary.csv). Each controller is shown at its final checkpoint on the planet where it trained. The change columns compare that result with the first saved checkpoint, generation 1 for Genetic and 20,480 training steps for PPO.

### Moon

| Training method | Final checkpoint | Finishes | Falls | Mean distance | Median finish time | Change in mean distance | Change in finishes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Genetic | Generation 30 | 0/5 | 2/5 | 10.53 m | No finishes | +8.11 m | 0 |
| PPO | 1,001,472 training steps | 4/5 | 1/5 | 76.92 m | 22.95 s | +77.34 m | +4 |

### Earth

| Training method | Final checkpoint | Finishes | Falls | Mean distance | Median finish time | Change in mean distance | Change in finishes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Genetic | Generation 30 | 0/5 | 0/5 | 2.12 m | No finishes | +2.42 m | 0 |
| PPO | 1,001,472 training steps | 4/5 | 1/5 | 81.07 m | 24.81 s | +78.87 m | +4 |

## Run another evaluation

Run these commands from the project root. The evaluator writes each run to a new folder under `evals/`.

```bash
python -m evals.races.evaluate
```

Use `--seeds 3 --stage-seeds 3` for a quick check, `--stage-seeds 50` to test every checkpoint on all 50 courses, or `--stages-only` to skip the saved-controller races. Use `--seed` to draw a different set of courses and `--runs <run-folder> ...` to choose training runs. By default, the evaluator uses the latest run with saved checkpoints for each method and training planet.

To build the side-by-side gait report from a completed gait sweep, run `python -m evals.gait.compare_gait evals/<evaluation-folder>` with the path to that sweep.
