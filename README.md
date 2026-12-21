# babylapse

Turn a folder of baby videos into one chronological "growing up" video:

1. **Read the recording time** of every video (QuickTime `creationdate` → container `creation_time` → date in the file name → file mtime).
2. **Pick the best 10 s of each video.** It samples frames at 2 fps, detects the face (OpenCV YuNet), and scores each window on how often the face is visible, how confident the detection is, how steady it is and how large it is.
3. **Align the face.** For every frame of the chosen window it fits a 5-point similarity transform (eyes, nose, mouth corners → a canonical face template). The transform is smoothed over time, so the face sits in the same place, at the same size and the same angle, in every clip.
4. **Render and merge.** It writes the clips in recording order, with the date (`DD/MM/YYYY`) in the lower right, and joins them into one H.264/AAC MP4.

## Install

Needs Python ≥ 3.10 and `ffmpeg`/`ffprobe` on `PATH`.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

The first run downloads the 230 kB YuNet face model to `~/.cache/babylapse/`.

## Usage

```bash
babylapse /path/to/videos -o timelapse.mp4 --timezone Europe/Amsterdam --plan plan.json
```

Useful options (see `babylapse --help`):

| option | default | meaning |
|---|---|---|
| `--length` | 10 | seconds per video |
| `--size` | 1080x1080 | output resolution, e.g. `1920x1080` |
| `--face-scale` | 0.12 | distance between the eyes as a fraction of output height (bigger means more zoom) |
| `--eye-y` | 0.42 | vertical position of the eyes |
| `--align` | smooth | `smooth` follows the face every frame; `fixed` uses one transform per clip; `none` turns face alignment off and shows each whole video, upright, fitted into the output |
| `--smooth` | 0.4 | smoothing time constant (s); larger is calmer but lags fast movement |
| `--fill` | blur | fill areas outside the source with a blurred copy (`blur`) or `black` |
| `--speed` | 1 | playback speed of the final video (`2` = twice as fast, `0.5` = half speed); the sound keeps its pitch |
| `--no-audio` | | drop the sound |
| `--no-auto-rotate` | | don't turn untagged sideways videos upright (see Notes) |
| `--timezone` | system | zone used to turn UTC timestamps into the displayed date |

`examples/run.py` is a starting point. It reads all videos from one directory and writes `timelapse.mp4` and `plan.json` into an output folder. Give the two directories first, then any babylapse option:

```bash
.venv/bin/python examples/run.py /path/to/videos          # writes to ./output/
.venv/bin/python examples/run.py /path/to/videos my_out   # writes to my_out/
.venv/bin/python examples/run.py /path/to/videos my_out --length 4 --speed 2   # 4 s per video, twice as fast
.venv/bin/python examples/run.py /path/to/videos my_out --align none           # no face alignment
```

It stores the settings in `plan.json` (see [Storing the settings in the plan](#storing-the-settings-in-the-plan)). The first time, the commented `DEFAULTS` in the script are used, with the options you give on top. Later runs use the stored settings and change only the options you give, so running it with just the two directories repeats the last run and adds new videos.

### Example without your own videos

```bash
.venv/bin/python examples/demo.py                # sample face: a public-domain NASA photo
.venv/bin/python examples/demo.py --face me.jpg  # or any photo with one face
```

This makes three synthetic videos in `examples/output/videos/`. Each has a moving, tilting and zooming face, a different size and orientation, and a different recording date: one from metadata just before midnight UTC, one from metadata, and one from the file name only. It then runs babylapse on them and writes `examples/output/timelapse.mp4` and `plan.json`.

### Overriding the automatic choices

With `--plan plan.json`, the chosen windows are saved after the analysis step. On later runs, if that file already exists, it is used and the analysis is skipped. Edit `start`/`end` to pick a different moment, `recorded` to fix a wrong date, or `rotate` (0, 90, 180 or 270, clockwise) to turn a video that is still sideways. Set `"skip": true` to leave a video out. Don't delete its entry: the video would then count as new on the next run and be added again. Use `--analyze-only` to only produce the plan.

### Storing the settings in the plan

Add `--save-settings` to store the input folders, the output file and all other options of the run in `plan.json`, next to the list of videos:

```bash
babylapse /path/to/videos -o timelapse.mp4 --plan plan.json --length 4 --align none --save-settings
babylapse --plan plan.json            # later: same videos, same output, same options
babylapse --plan plan.json --speed 2  # an option given on the command line wins, for this run only
```

The file then looks like `{"settings": {"inputs": [...], "output": "...", "length": 4.0, ...}, "videos": [...]}`. Every option not given on the command line is taken from `settings`, so you can also change them by editing the file (option names with `_` instead of `-`, e.g. `date_format`, `no_audio`). Paths are stored as absolute paths. Run with `--save-settings` again to store changed options. `--plan`, `--analyze-only`, `--no-rescan` and `--no-cache` are not stored. A plan without settings is still a plain list of videos, as before.

### Adding new videos later

Run the same command again on the same output folder. Videos in the source folder that are not in `plan.json` yet are analysed and added in recording order. Videos already in the plan are not analysed again. Use `--no-rescan` to use the plan as it is.

The output may sit inside the video folder: babylapse never treats its own files as source videos. It skips the output file, its `<output name>_segments/` folder and its temporary folders. It also skips any other file it wrote, for example a renamed copy of an earlier timelapse, because it tags every file it writes with a `comment` holding a small manifest.

If every new video was recorded after the last video in the existing timelapse, only the new videos are rendered and appended to it. The clips already in it are not rendered or joined again, and with `--speed` only the new part is sped up. The timelapse is rebuilt instead when a new video is older than its last clip, or when something that affects the existing clips has changed: the plan, a source file, `--speed` or another rendering option. A timelapse made by an older version of babylapse has no manifest, so it is rebuilt once. If nothing is new, the timelapse is left as it is.

Every rendered clip is kept in `<output name>_segments/` next to the output (for example `output/timelapse_segments/`). On later runs a clip is rendered again only when something that affects it has changed: its plan entry, the source file, or a rendering option such as `--size`, `--align` or `--date-format`. All other clips are reused, so adding a few videos only renders those few. The final video is then joined from the clips without re-encoding them. With `--speed` other than 1, the whole joined video is still re-encoded once. Clips that are no longer needed are deleted. Use `--no-cache` to render everything again and keep no clips.

## Notes

- Videos shorter than the segment length are used whole.
- If no face is found in a window, the clip is centre-cropped and a warning is printed.
- When several faces are visible, the largest one is chosen first and then tracked, so a parent's face won't steal the alignment.
- Phone rotation metadata is applied automatically by OpenCV.
- Some phone videos have no rotation metadata and play sideways, typically when the phone pointed straight down as recording started. For videos without a rotation tag, a few frames are turned by 0/90/180/270 degrees and the face detector is run on each. If another orientation finds the face clearly more confidently, the video is turned and a message is printed. The correction is saved as `rotate` in the plan. Turn this off with `--no-auto-rotate`.

## Tests

```bash
.venv/bin/pytest
```
