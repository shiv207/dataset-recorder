"""Per-domain diagnostics for Isaac rollouts. Includes skipped calibration requests."""
import argparse
from collections import Counter
from pathlib import Path
import json
import math
import statistics


def analyze(rows):
    failures = Counter()
    errors = []
    for row in rows:
        if "calibration_error" in row:
            failures["calibration"] += 1
            continue
        goal = row.get("remembered_target")
        if goal is not None:
            errors.append(math.dist(goal[:2], row["position_m"])*1000)
        if row["success"]:
            continue
        if row["rejected_actions"]:
            failures["rejected"] += 1
        elif row["attached"]:
            failures["attached_under_1mm" if row["lift_m"] < .001 else "incomplete_lift"] += 1
        elif not row["suction_steps"]:
            failures["no_suction"] += 1
        elif row["min_suction_xy_error_m"] > .008:
            failures["miss_over_8mm"] += 1
        else:
            failures["near_miss"] += 1
    return dict(successes=sum(r["success"] for r in rows), trials=len(rows),
                target_identified=(sum(bool(r["target_identified"]) for r in rows)
                                   if any(r.get("target_identified") is not None for r in rows) else None),
                attached=sum(r["attached"] for r in rows),
                failures=dict(failures), median_error_mm=round(statistics.median(errors), 2) if errors else None,
                over_8mm=sum(d > 8 for d in errors), localized=len(errors))


def breakdown(rows):
    """Descriptive groups only. Action choice depends on the observation."""
    groups = {}
    for row in rows:
        env = row.get("environment") or {}
        choice = row.get("adaptation") or {}
        factors = dict(color=row["target_color"], action=choice.get("action", "none"),
                       palette=env.get("palette", "original"))
        if env:
            exposure = env["exposure"]
            factors["exposure"] = "low" if exposure < .85 else "high" if exposure > 1.05 else "middle"
        for factor, value in factors.items():
            groups.setdefault(factor, {}).setdefault(str(value), []).append(row)
    return {name: {value: analyze(group) for value, group in parts.items()}
            for name, parts in groups.items()}


def preview(folder, number):
    """First three reset views in each suite with actual pickup counts."""
    from PIL import Image, ImageDraw, ImageFont
    suites = [(f"training-{number}", "Exploration"),
              (f"test-{number}-selected", "Unseen tables"),
              (f"workshop-{number}-selected", "Workshop")]
    if (folder/"single.json").exists():
        suites[0] = ("single","Single block")
    if (folder/"dim.json").exists():
        suites.append(("dim","Low light with four blocks"))
    sheet = Image.new("RGB", (832, 60+330*len(suites)), "#111923")
    draw = ImageDraw.Draw(sheet)
    def font(size):
        try:
            return ImageFont.truetype("arial.ttf", size)
        except OSError:
            return ImageFont.load_default()
    draw.text((16, 13), "AXIOM    /    Isaac Sim pickup trials", font=font(25), fill="white")
    for i, (name, title) in enumerate(suites):
        report = folder / (name + ".json")
        rows = json.loads(report.read_bytes())["rollouts"]
        seeds = list(dict.fromkeys(r["seed"] for r in rows))
        y = 60 + i*330
        draw.text((16,y), f"{title}     {sum(r['success'] for r in rows)}/{len(rows)}", font=font(19), fill="#79dada")
        for j, seed in enumerate(seeds[:3]):
            x = 16+j*272
            group = [r for r in rows if r["seed"] == seed]
            with Image.open(report.with_suffix(".views") / f"{seed}.png") as frame:
                sheet.paste(frame, (x, y+30))
            count = sum(r["success"] for r in group)
            draw.text((x,y+293), f"Seed {seed}    {count}/{len(group)} lifted", font=font(16), fill="white")
    sheet.save(folder / f"scenes-{number}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--preview", type=int, metavar="ROUND")
    parser.add_argument("--details", action="store_true", help="Save grouped diagnostics")
    args = parser.parse_args()
    details = {}
    for path in sorted(args.folder.glob("*.json")):
        rows = json.loads(path.read_bytes()).get("rollouts")
        if rows:
            print(path.stem, json.dumps(analyze(rows)))
            if args.details:
                details[path.stem] = dict(overall=analyze(rows), groups=breakdown(rows))
    if args.details:
        (args.folder / "diagnostics.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    if args.preview:
        preview(args.folder, args.preview)


if __name__ == "__main__":
    main()
