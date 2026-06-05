# AI Temporal Planning: The Lasagne Problem

An AI temporal planner schedules the steps of cooking lasagne, respecting durations and ordering constraints.

Part of my portfolio of small, from-scratch visualisations of computer-science ideas. Built on numpy and matplotlib, so every moving part is visible.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python lasagna_planning.py                  # live animated window
python lasagna_planning.py --save out.gif   # export a looping GIF
python lasagna_planning.py --save out.mp4   # smaller file, best for the web (needs ffmpeg)
```
