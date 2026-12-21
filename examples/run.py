"""Example: run babylapse on one directory of videos, keeping the settings in plan.json.

    .venv/bin/python examples/run.py /path/to/videos              # writes to ./output/
    .venv/bin/python examples/run.py /path/to/videos my_output    # writes to my_output/
    .venv/bin/python examples/run.py /path/to/videos my_output --length 4 --speed 2   # 4 s per video, twice as fast
    .venv/bin/python examples/run.py /path/to/videos my_output --align none   # no face alignment, whole videos upright

Give the two directories first, then any babylapse option (`babylapse --help` lists them all).

The settings are stored in plan.json in the output folder, next to the list of videos.
- The first time (no settings in plan.json yet), DEFAULTS below are used, with the
  options you give on top, and all of them are stored.
- Later runs use the stored settings. Only the options you give change them, and those
  changes are stored too. So running again with just the two directories repeats the
  last run, and analyses and renders only videos that are new in the video folder.

Note: plan.json also stores the chosen segments, so after changing --length, delete
the "videos" list in plan.json (or use another output folder) to choose them again.
--speed, --align and the other rendering options apply without re-analysis.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from babylapse.cli import main as babylapse
from babylapse.pipeline import load_settings

# Used only when plan.json holds no settings yet. Change them to taste.
DEFAULTS = [
    # What is taken from each video
    "--length", "10",            # seconds per video
    "--sample-fps", "2",         # frames per second analysed when choosing the window
    "--min-confidence", "0.6",   # face detector score threshold

    # Output format
    "--size", "1080x1080",       # WIDTHxHEIGHT
    "--fps", "30",               # frame rate
    "--speed", "1",              # 2 = twice as fast, 0.5 = half speed (sound keeps its pitch)
    "--crf", "20",               # x264 quality, lower is better
    "--preset", "medium",        # x264 preset: veryfast ... slow

    # Face alignment (--face-scale, --eye-y and --smooth have no effect with --align none)
    "--align", "smooth",         # smooth: follow the face; fixed: one transform per clip; none: off
    "--face-scale", "0.12",      # distance between the eyes / output height (bigger = more zoom)
    "--eye-y", "0.42",           # vertical eye position / output height
    "--smooth", "0.4",           # smoothing time constant in seconds
    "--fill", "blur",            # fill outside the source frame: blur or black

    # Date label
    "--timezone", "Europe/Amsterdam",  # zone for the displayed date
    "--date-format", "%d/%m/%Y",       # strftime format
    "--font-scale", "1.0",             # label size multiplier

    # Optional extras:
    # "--no-audio",              # drop the sound
]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Any other arguments, after the directories, are passed on to babylapse, "
               "e.g. --length 5 --speed 2.5 --align none. See `babylapse --help`.",
    )
    p.add_argument("video_dir", type=Path, help="directory with the videos")
    p.add_argument("output_dir", type=Path, nargs="?", default=Path("output"),
                   help="directory for timelapse.mp4 and plan.json (default: %(default)s)")
    args, options = p.parse_known_args()

    if not args.video_dir.is_dir():
        raise SystemExit(f"not a directory: {args.video_dir}")
    stray = [o for o in options if not o.startswith("-") and Path(o).is_dir()]
    if stray:
        raise SystemExit(f"give the output directory before the options: {stray[0]}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "timelapse.mp4"
    plan = args.output_dir / "plan.json"

    stored = load_settings(plan) if plan.exists() else {}
    if stored:
        print(f"Using the settings stored in {plan}" + (f", changed by: {' '.join(options)}" if options else ""))

    babylapse([
        str(args.video_dir),
        "--output", str(output),   # final video
        "--plan", str(plan),       # chosen windows and settings; reused next run
        "--save-settings",         # store the settings used in plan.json
        *([] if stored else DEFAULTS),
        *options,                  # given last, so they win over DEFAULTS and the stored settings
    ])
    print(f"Done: {output}")


if __name__ == "__main__":
    main()
