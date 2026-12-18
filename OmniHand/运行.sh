#!/bin/bash
set -euo pipefail
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [[ $(uname -sm) != "Linux x86_64" ]]; then
    echo '完整物理环境需要 Linux x86_64。' >&2
    exit 2
fi
bwrap=$(command -v bwrap || true)
if [[ -z $bwrap ]]; then
    bwrap="$here/tools/bwrap-linux-x86_64"
fi
if [[ -n ${OMNIHAND_OUTPUT:-} ]]; then
    result=$OMNIHAND_OUTPUT
else
    result="$here/output"
fi
mkdir -p -- "$result"
result=$(realpath -- "$result")
cmd=(--die-with-parent --unshare-user --unshare-pid --unshare-uts
     --proc /proc --dev-bind /dev /dev --ro-bind /sys /sys
     --ro-bind /usr /usr --ro-bind /etc /etc --tmpfs /tmp
     --bind "$here/root/data" /data
     --ro-bind "$here/app" /app
     --bind "$result" /result
     --chdir /app/omnihand_rubik_share_20261201
     --setenv PATH /data/omnihand_bin:/usr/local/bin:/usr/bin:/bin
     --setenv HOME /result --setenv XDG_CACHE_HOME /result/cache
     --setenv MESA_SHADER_CACHE_DISABLE true
     --unsetenv PYTHONPATH --unsetenv PYTHONHOME --unsetenv MUJOCO_EGL_DEVICE_ID
     --setenv PYTHONDONTWRITEBYTECODE 1
     --setenv RUBIKLAB_PROJECT /data/sda1/dexterous_rubik
     --setenv RUBIKLAB_RUNS /result
     --setenv RUBIKLAB_PROFILE_DIR /data/omnihand_profiles
     --setenv RUBIKLAB_MEDIA /data/omnihand_media
     --setenv RUBIKLAB_PHYSICS_PYTHON /data/swj/ops/v15_speedup_v1_20261111/env_rl/bin/python
     --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --setenv MKL_NUM_THREADS 1)
if [[ -d /dev/dri ]]; then
    cmd+=(--tmpfs /dev/dri)
fi
for system_dir in /bin /lib /lib64 /sbin; do
    if [[ -L $system_dir ]]; then
        cmd+=(--symlink "$(readlink -- "$system_dir")" "$system_dir")
    elif [[ -d $system_dir ]]; then
        cmd+=(--ro-bind "$system_dir" "$system_dir")
    fi
done
python=/data/swj/ops/v15_speedup_v1_20261111/env_rl/bin/python
if [[ $# == 0 ]]; then
    set -- web
fi
if [[ $1 == demo ]]; then
    set -- solve "B U"
elif [[ $1 == baseline ]]; then
    set -- replay v15 --recording /data/omnihand_original
fi
exec "$bwrap" "${cmd[@]}" "$python" -B -m rubiklab "$@"
