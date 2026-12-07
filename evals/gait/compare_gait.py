"""Build side-by-side gait findings from a completed checkpoint report."""

import argparse
import json
from pathlib import Path

def build_report(folder):
    """Pair replays and their held-out stage averages for each finding."""
    source = (folder / "gait-report.html").read_text()
    payload = source.split('id="data">', 1)[1].split("</script>", 1)[0]
    data = json.loads(payload)
    replays = {(r["method"], r["trained_on"], r["environment"], r["period"]): r for r in data["replays"]}
    summaries = {(r["run"], r["checkpoint"], r["environment"]): r for r in data["summary"]
                 if r["cohort"] == "evaluation"}

    def pair(title, explanation, *keys):
        return {"title": title, "explanation": explanation, "sides": [
            {"replay": replay, "stats": summaries[replay["run"], replay["checkpoint"], replay["environment"]]}
            for key in keys if (replay := replays.get(key)) is not None
        ]}

    comparisons = [
        pair("Earth PPO falls more often on the Moon",
             "The same controller spends less time with either foot on the ground on the Moon. "
             "It covers less distance and falls more often, even though its measured strides can be long.",
             ("ppo", "Earth", "Earth", "Late"), ("ppo", "Earth", "Moon", "Late")),
        pair("Moon PPO stays upright on Earth but moves less",
             "Under Earth gravity both feet spend more of the rollout on the ground. "
             "The controller takes much shorter strides and travels less, even with fewer falls.",
             ("ppo", "Moon", "Moon", "Late"), ("ppo", "Moon", "Earth", "Late")),
        pair("Moon PPO learns to take longer forward strides",
             "Compare the first and final checkpoints on the Moon. Look for changes in stride, fall count, "
             "and how often the motor commands approach their limits.",
             ("ppo", "Moon", "Moon", "Early"), ("ppo", "Moon", "Moon", "Late")),
        pair("PPO and genetic training produce different Moon gaits",
             "At the final saved stages, PPO uses near-limit commands more often and advances further "
             "between touchdowns of the same foot.",
             ("genetic", "Moon", "Moon", "Late"), ("ppo", "Moon", "Moon", "Late")),
        pair("The Moon genetic gait changes across generations",
             "By generation 30, overlapping foot contact is less common and consecutive single-foot "
             "touchdowns alternate more often. Distance improves and falls become more common.",
             ("genetic", "Moon", "Moon", "Early"), ("genetic", "Moon", "Moon", "Late")),
    ]
    if any(len(item["sides"]) != 2 for item in comparisons):
        raise ValueError("The report needs Earth and Moon runs for both methods and their early and late replays.")
    template = Path(__file__).resolve().parents[2] / "ui" / "gait-comparison.html"
    output = folder / "gait-comparison.html"
    output.write_text(template.read_text().replace(
        "GAIT_COMPARISON_DATA", json.dumps(comparisons).replace("<", "\\u003c")
    ))
    print(output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder containing gait-report.html")
    build_report(parser.parse_args().folder)
