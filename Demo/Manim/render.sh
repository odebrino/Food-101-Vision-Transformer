#!/bin/bash
set -eu
seq 0 11 | xargs -P 3 -n1 bash part.sh
bash join.sh
