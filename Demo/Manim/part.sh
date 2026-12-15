#!/bin/bash
set -eu
i=$1
export START=$((20*i)) STOP=$((20*i+20))
python -m manim render --renderer=cairo --disable_caching --format mp4 -r 1920,1080 --fps 24 --media_dir media$i -o seg$i flow.py FoodFlow >render$i.log 2>&1
cp media$i/videos/flow/1080p24/seg$i.mp4 seg$i.mp4
