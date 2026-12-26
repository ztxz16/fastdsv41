#!/usr/bin/env bash
# Linux, Bash 5, private Ninja build. Run from the source tree.
set -euo pipefail
umask 077
ulimit -c 0
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0}
build=${BUILD_DIR:-build}
compile() { ninja -C "$build" -j "${JOBS:-8}" "$@" >&2; }

replay() {
    local file type first=0 end
    declare -A kinds=([11]=Q3_K [12]=Q4_K [16]=IQ2_XXS [17]=IQ2_XS [18]=IQ3_XXS
                      [19]=IQ1_S [22]=IQ2_S [29]=IQ1_M [42]=Q2_0)
    local -a targets=()
    for file in "$@"; do
        [[ -f $file && -r $file ]] || { echo "missing fixture: $file" >&2; return 1; }
        type=$(od -An -tu4 -j4 -N4 -- "$file" | tr -d ' ')
        [[ $type && ${kinds[$type]:-} ]] || { echo "unsupported fixture: $file" >&2; return 1; }
        targets+=("gguf_${kinds[$type]}")
    done
    compile "${targets[@]}"
    # Replay consecutive fixtures of the same format in one CUDA process.
    while (( first < ${#targets[@]} )); do
        end=$((first+1))
        while (( end < ${#targets[@]} )) && [[ ${targets[end]} == "${targets[first]}" ]]; do
            end=$((end+1))
        done
        "$build/${targets[first]}" "${@:first+1:end-first}"
        first=$end
    done
}

case ${1:-help} in
    replay) shift; (( $# > 0 )); time replay "$@"; exit ;;
    lab) shift; compile gguf_lab ;;
    *) echo "bash bench/gguf.sh replay FILE.gmm [FILE.gmm ...]"
       echo "bash bench/gguf.sh lab NEW_DIRECTORY|- MODEL --warm FILE --suite FILE [options]"
       exit 2 ;;
esac

coproc LAB { OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} exec "$build/gguf_lab" "$@"; }
pid=$LAB_PID
from=${LAB[0]}
to=${LAB[1]}
receive() {
    local line
    while IFS= read -r line <&"$from"; do
        printf '%s\n' "$line"
        [[ $line == "$1"* ]] && return 0
    done
    wait "$pid" || return $?
    echo "missing $1" >&2
    return 1
}
receive 'LAB READY'
echo run >&"$to"
receive 'DONE '
while true; do
    printf 'check (fixed trace), step (build+reload+suite), run, quit > ' >&2
    IFS= read -r cmd || break
    start=$EPOCHREALTIME
    end='DONE '
    case $cmd in
        quit) break ;;
        run) ;;
        check|step)
            if ! compile gguf_policy; then
                echo "policy build failed; old module retained" >&2
                continue
            fi
            if [[ $(LC_ALL=C ninja -C "$build" -n gguf_lab) != *'no work to do.' ]]; then
                echo "Non-policy changes require restarting the lab." >&2
                continue
            fi
            if [[ $cmd == check ]]; then end='CHECK '; else cmd=reload; fi ;;
        *) continue ;;
    esac
    echo "$cmd" >&"$to"
    receive "$end"
    LC_ALL=C awk -v a="$start" -v b="$EPOCHREALTIME" 'BEGIN { printf "ITERATION wall_s=%.3f\n", b-a }'
done
echo quit >&"$to"
wait "$pid"
