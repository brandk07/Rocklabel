#!/bin/bash
# ./collect.sh SET FIRST COUNT [workers]   -> see collect.py
cd "$(dirname "$0")"
source /opt/ros/lyrical/setup.bash
source ../install/setup.bash
exec python3 collect.py "$1" "$2" "$3" --workers "${4:-6}"
