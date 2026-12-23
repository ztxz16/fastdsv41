#!/usr/bin/env bash
# Linux, Bash 5, Ninja. Use a private build directory and one writer at a time.
set -euo pipefail
umask 077
ulimit -c 0
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0}
build=${BUILD_DIR:-build}
compile() { ninja -C "$build" -j "${JOBS:-6}" "$@" >&2; }
# The running process cannot pick up changes to headers or the rest of the
# engine. Fail closed rather than time an old binary after editing those.
fixed_sources() {
    find app engine CMakeLists.txt bench/exl3_lab.cpp bench/exl3_step.{cpp,h} bench/exl3_fixture.h \
        -type f ! -path engine/src/devices/verify_plan.cpp \
        ! -path engine/src/devices/numas/exl3_verify.cpp \
        ! -path engine/src/devices/cuda/linear/fastllm-exl3-direct.cu \
        ! -path engine/src/exl3.cpp ! -path engine/src/exl3-cpu-affine.h \
        -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum
}
case ${1:-help} in
    replay)
        shift
        time { compile exl3_replay && "$build/exl3_replay" "$@"; }
        exit $? ;;
    lab)
        shift
        fixed=$(fixed_sources)
        compile exl3_lab ;;
    *)
        echo "bash bench/exl3.sh replay FILE [both|gpu|cpu] [threads] [iterations]"
        echo "bash bench/exl3.sh lab MODEL --warm FILE --suite FILE [other fastdsv41 options]"
        exit 2 ;;
esac
# Keep the worker private. Don't interpret terminal commands as shell code.
coproc LAB { exec "$build/exl3_lab" "$@"; }
pid=$LAB_PID
from=${LAB[0]}
to=${LAB[1]}
receive() {
    local line
    while IFS= read -r line <&"$from"; do
        printf '%s\n' "$line"
        [[ $line == "$1"* ]] && return 0
    done
    echo "lab exited before $1" >&2
    wait "$pid" || return $?
    return 1
}
receive "LAB READY"
echo run >&"$to"
receive 'DONE '
while true; do
    printf 'step (build+reload), run (same module), quit > ' >&2
    IFS= read -r command || break
    start=$EPOCHREALTIME
    case $command in
        quit) break ;;
        run) ;;
        step)
            now=$(fixed_sources)
            if [[ $now != "$fixed" ]]; then
                echo 'Non-reloadable source changed; quit and restart the lab.' >&2
                continue
            fi
            if ! compile exl3_step; then
                echo 'Build failed; keeping previous generation.' >&2
                continue
            fi
            command=reload ;;
        *) continue ;;
    esac
    end=$EPOCHREALTIME
    echo "$command" >&"$to"
    receive 'DONE '
    LC_ALL=C awk -v a="$start" -v b="$end" -v c="$EPOCHREALTIME" \
        'BEGIN { printf "ITERATION build_s=%.3f wall_s=%.3f\n", b-a, c-a }'
done
echo quit >&"$to"
wait "$pid"
