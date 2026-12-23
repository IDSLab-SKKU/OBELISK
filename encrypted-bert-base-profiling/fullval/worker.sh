#!/usr/bin/env bash
# Node-side helper for fullval/fullval.py. The driver streams this file to a node
# (`bash -s -- <command> ...` over ssh, or locally), so nothing has to be installed
# there first. Every command prints plain KEY=VALUE lines or a short status word.
#
#   info <gpu>                       GPU model, UUID, driver, memory, power limit; host CPUs and memory
#   gpustate <gpu>                   used MiB and the PIDs of every compute process on the GPU (any user)
#   gpufree <gpu> <secs> <timeout>   wait until the GPU has had no compute process and < 100 MiB used
#                                    for <secs> consecutive seconds; exit 3 on timeout
#   memok <min_free_pct>             exit 0 if MemAvailable is at least <min_free_pct> % of MemTotal
#   diskfree <dir>                   free GiB of the file system holding <dir>
#   sha256tree <dir>                 "sha256  name" for every regular file in <dir>, sorted by name
#   launch <jobdir> <name> <cwd> <envfile> <cmd ...>
#                                    start <cmd> detached in <cwd> with <envfile> sourced; stdout and
#                                    stderr go to <jobdir>/<name>.log, the PID to <name>.pid and the
#                                    exit code, once it exits, to <name>.rc; prints the PID
#   poll <jobdir> <name>             "running <pid>", "done <rc>" or "lost" (no exit code, no process)
#   kill <jobdir> <name> <expect>    kill the job's PID, only if its command line contains <expect>
#                                    (never by name pattern); TERM, then KILL after 30 s
set -uo pipefail
cmd=${1:-}; shift || true

gpu_uuid() { nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader 2>/dev/null | tr -d ' '; }

case "$cmd" in
info)
    g=$1
    q=$(nvidia-smi -i "$g" --query-gpu=name,uuid,driver_version,memory.total,power.limit --format=csv,noheader,nounits 2>/dev/null)
    IFS=',' read -r name uuid drv memt pl <<< "$q"
    echo "gpu_name=$(echo "$name" | sed 's/^ *//')"
    echo "gpu_uuid=$(echo "$uuid" | tr -d ' ')"
    echo "driver=$(echo "$drv" | tr -d ' ')"
    echo "gpu_mem_mib=$(echo "$memt" | tr -d ' ')"
    echo "power_limit_w=$(echo "$pl" | tr -d ' ')"
    echo "cpus=$(nproc)"
    awk '/^MemTotal:/{print "mem_total_kib="$2} /^MemAvailable:/{print "mem_avail_kib="$2}' /proc/meminfo
    echo "hostname=$(hostname)"
    echo "hostname_s=$(hostname -s 2>/dev/null)"
    echo "hostname_f=$(hostname -f 2>/dev/null)"
    echo "home=$HOME"
    echo "user=$(id -un)"
    ;;
gpustate)
    g=$1; u=$(gpu_uuid "$g")
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null \
           | tr -d ' ' | awk -F, -v u="$u" '$1==u{print $2}' | tr '\n' ' ')
    echo "used_mib=$used"
    echo "pids=$apps"
    ;;
gpufree)
    g=$1; need=$2; timeout=$3; u=$(gpu_uuid "$g"); ok=0; t0=$(date +%s)
    while :; do
        used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
        apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null \
               | tr -d ' ' | awk -F, -v u="$u" '$1==u{print $2}' | tr '\n' ' ')
        if [ -z "${apps// /}" ] && [ "${used:-99999}" -lt 100 ]; then ok=$((ok+1)); else ok=0; fi
        [ $ok -ge "$need" ] && { echo "free used_mib=$used"; exit 0; }
        if [ $(( $(date +%s) - t0 )) -ge "$timeout" ]; then echo "busy used_mib=$used pids=$apps"; exit 3; fi
        sleep 1
    done
    ;;
memok)
    pct=$(awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} END{printf "%d", 100*a/t}' /proc/meminfo)
    echo "mem_free_pct=$pct"
    [ "$pct" -ge "$1" ]
    ;;
diskfree)
    mkdir -p "$1" 2>/dev/null
    df -Pk "$1" | awk 'NR==2{printf "free_gib=%.1f\n", $4/1048576}'
    ;;
sha256tree)
    cd "$1" || exit 1
    find . -maxdepth 1 -type f -printf '%f\n' | LC_ALL=C sort | while read -r f; do sha256sum "$f"; done
    ;;
launch)
    jd=$1; name=$2; cwd=$3; envf=$4; shift 4
    mkdir -p "$jd"; rm -f "$jd/$name.rc" "$jd/$name.pid" "$jd/$name.log"
    setsid nohup bash -c '
        jd=$1; name=$2; cwd=$3; envf=$4; shift 4
        cd "$cwd" || { echo 97 > "$jd/$name.rc"; exit 0; }
        if [ -n "$envf" ]; then set -a; . "$envf"; set +a; fi
        "$@" > "$jd/$name.log" 2>&1 < /dev/null &
        child=$!
        echo "$child" > "$jd/$name.pid"
        wait "$child"; rc=$?
        echo "$rc" > "$jd/$name.rc.tmp" && mv "$jd/$name.rc.tmp" "$jd/$name.rc"
    ' _ "$jd" "$name" "$cwd" "$envf" "$@" > /dev/null 2>&1 < /dev/null &
    for _ in $(seq 100); do [ -s "$jd/$name.pid" ] || [ -s "$jd/$name.rc" ] && break; sleep 0.1; done
    if [ -s "$jd/$name.pid" ]; then cat "$jd/$name.pid"; else echo "launch-failed"; exit 1; fi
    ;;
poll)
    jd=$1; name=$2
    if [ -s "$jd/$name.rc" ]; then echo "done $(cat "$jd/$name.rc")"; exit 0; fi
    pid=$(cat "$jd/$name.pid" 2>/dev/null)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "running $pid"; exit 0; fi
    sleep 2
    if [ -s "$jd/$name.rc" ]; then echo "done $(cat "$jd/$name.rc")"; else echo "lost"; fi
    ;;
kill)
    jd=$1; name=$2; expect=$3
    pid=$(cat "$jd/$name.pid" 2>/dev/null)
    [ -n "$pid" ] || { echo "no-pid"; exit 0; }
    if ! kill -0 "$pid" 2>/dev/null; then echo "not-running $pid"; exit 0; fi
    if ! tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -qF -- "$expect"; then
        echo "pid $pid does not run $expect, left alone"; exit 1
    fi
    kill -TERM "$pid"
    for _ in $(seq 30); do kill -0 "$pid" 2>/dev/null || { echo "killed $pid"; exit 0; }; sleep 1; done
    kill -KILL "$pid" 2>/dev/null; echo "killed -9 $pid"
    ;;
*)
    echo "unknown command: $cmd"; exit 2 ;;
esac
