"""Core data-processing pipeline for Discord training data extraction."""

import sys

# Force line-buffered output so piping through tee (e.g. in tmux) flushes immediately.
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
