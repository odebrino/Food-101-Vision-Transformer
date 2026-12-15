#!/bin/bash
set -eu
for i in {0..11}; do
    test "$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 seg$i.mp4)" = 480
    echo "file seg$i.mp4"
done >parts.txt
ffmpeg -v error -y -f concat -safe 0 -i parts.txt -map 0:v -c copy -movflags +faststart Food-101-Demo.mp4
ffmpeg -loglevel error -xerror -i Food-101-Demo.mp4 -f null -
ffprobe -v error -show_entries stream=codec_type,width,height,duration,nb_frames,pix_fmt Food-101-Demo.mp4
