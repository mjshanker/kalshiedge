# AGENTS.md — Codex Agent Instructions

## Project: Kalshi Edge Detection System Redesign

This is a prediction market edge detection system for Kalshi. It monitors sports and economic markets, computes win probabilities, and alerts when model probability diverges from market price.

## Setup
```bash
pip install -r requirements.txt
```

## Testing
```bash
python -m pytest tests/ -v
```

## Architecture
See `DESIGN_SPEC.md` for the complete redesign specification from GPT Pro.

## Work Streams
Each task file in `tasks/` is a self-contained work stream. When assigned a task:
1. Read the relevant `tasks/wsN-*.md` file
2. Read `DESIGN_SPEC.md` for overall context
3. Read the reference source files mentioned in the task
4. Create new files in the specified directories (don't modify originals unless instructed)
5. Write comprehensive tests
6. Run tests and ensure they pass

## Code Style
- Python 3.12+
- Type hints on all functions
- Docstrings with formulas where applicable
- Pure functions where possible (no side effects in math modules)
- pytest for testing

## Directory Structure (new modules)
```
pricing/          — WS1: Fee engine + bid/ask reconstruction
benchmarks/       — WS2: Sportsbook odds ingestion + consensus
models/           — WS3: Anchored in-play probability models
matching/         — WS4: Kalshi ↔ odds event matcher
storage/          — WS5: SQLite event store
backtest/         — WS5: Replay engine + metrics
outcomes/         — WS6: Kalshi settlement tracker
tests/            — All test files
```
