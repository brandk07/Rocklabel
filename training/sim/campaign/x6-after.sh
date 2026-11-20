#!/bin/bash
# Runs round X6 once rounds X3 and X4 are finished.
cd "$(dirname "$0")"
while systemctl --user is-active -q xarms-x3 || systemctl --user is-active -q xarms-x4; do sleep 60; done
./xarms.sh arms-x6.txt
