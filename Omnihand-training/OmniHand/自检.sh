#!/bin/bash
set -euo pipefail
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
for profile in solver 018 ppo signed; do
    bash "$here/运行.sh" doctor --profile "$profile"
done
bash "$here/运行.sh" plan "B U"
bash "$here/运行.sh" timing
