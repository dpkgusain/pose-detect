# Yoga Pose Analysis POC (Phase 1)

Analyze a person performing a named yoga pose in a local video. Computer vision extracts body landmarks and measurements; an LLM then explains what those numbers suggest.

This is a posture-analysis proof of concept, not a medical or injury-prevention system.

## What Phase 1 does

```text
User provides video
        +
User provides yoga pose name
        ↓
Extract video frames
        ↓
Detect body landmarks
        ↓
Obtain body coordinates
        ↓
Calculate useful pose measurements
        ↓
Send structured pose information + expected pose
to an LLM
        ↓
Receive evaluation and recommendations
```

Phase 1 does **not** include live webcam tracking or automatic pose recognition. You name the pose yourself.

## Project layout

```text
main.py                 Runnable entry point
yoga_analyzer/
  video/                Open and sample video frames
  pose/                 MediaPipe landmark extraction
  analysis/             Joint angles and other measurements
  llm/                  LLM evaluation of structured data
  pipeline.py           Stage runner
tests/                  Independent checks for each stage
```

## Setup

Python 3.10+ (verified with 3.14). Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy the environment template and add an LLM key if you want evaluation (the vision stages work without it):

```bash
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. Optional:

- `OPENAI_MODEL` (default `gpt-4o-mini`)
- `OPENAI_BASE_URL` for an OpenAI-compatible endpoint

The first pose-estimation run downloads a MediaPipe Pose Landmarker model into `models/`.

## Usage

Complete evaluation:

```bash
python main.py --video ./sample.mp4 --pose "Warrior II"
```

Independent stages:

```bash
# video → landmarks
python main.py --video ./sample.mp4 --pose "Warrior II" --stage landmarks

# video → measurements
python main.py --video ./sample.mp4 --pose "Warrior II" --stage measurements --output-dir ./output

# measurements → LLM
python main.py --pose "Warrior II" --stage llm --measurements ./output/measurements.json

# video → complete evaluation
python main.py --video ./sample.mp4 --pose "Warrior II" --stage full --output-dir ./output
```

Useful flags:

- `--sample-fps 5` — how many frames to analyze per second
- `--model lite|full|heavy` — MediaPipe pose model size
- `--min-visibility 0.5` — drop frames with weak landmark confidence
- `--output-dir ./output` — write `landmarks.json`, `measurements.json`, and `evaluation.json`
- `--verbose` — debug logging

A typical run prints:

- detected landmarks from a representative frame
- calculated pose measurements
- LLM evaluation
- recommended improvements

## Tests

```bash
source .venv/bin/activate
pytest
```

The tests cover:

- video open/sample and invalid-file handling
- geometry and measurement math from synthetic landmarks
- CLI stage wiring
- landmarks stage on a dummy video (no person expected)

The LLM stage is skipped unless `OPENAI_API_KEY` is set.

## Notes

- Assume one person is in the video.
- Measurements use normalized image coordinates and MediaPipe world landmarks. Joint angles are in degrees (180 is straight, 90 is a right angle).
- The LLM never reads the video. It only sees the structured measurements produced by the vision layer.
