#!/usr/bin/env bash
# Time, peak RAM and stripped binary size of this port against raytracing-c,
# on the same machine. Median of 3 runs. Needs ../raytracing-c, gcc and zig.
# Prints a Markdown table.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
zig build-exe src/main.zig -O ReleaseFast -mcpu=native -lc -femit-bin="$work/ray-port"
gcc -O3 -march=native -ffp-contract=off -fopenmp ../raytracing-c/main.c -o "$work/ray-c" -lm

size() { strip -o "$work/stripped" "$1"; echo "$(( $(stat -c %s "$work/stripped") / 1024 )) KB"; }

# "<median seconds> s | <max MB> MB" for a command, run in a scratch folder
measure() {
  for _ in 1 2 3; do
    ( cd "$work" && /usr/bin/time -f '%e %M' "$@" >/dev/null ) 2>>"$work/t"
  done
  sort -n "$work/t" | sed -n 2p | awk '{ printf "%.2f s | %.1f MB", $1, $2 / 1024 }'
  rm "$work/t"
}

cpus=$(nproc)
echo "$(lscpu | sed -n 's/^Model name: *//p'), $cpus threads, zig $(zig version)"
echo
echo "| Run | C wall | C RAM | Zig wall | Zig RAM |"
echo "| --- | --- | --- | --- | --- |"
for args in "4 1" "4 $cpus" "64 $cpus"; do
  set -- $args
  echo "| $1 spp, $2 threads | $(measure "$work/ray-c" "$1" --threads "$2") | $(measure "$work/ray-port" "$1" --threads "$2") |"
done
echo
echo "| Binary, stripped | C | Zig |"
echo "| --- | --- | --- |"
echo "| | $(size "$work/ray-c") | $(size "$work/ray-port") |"
rm -r "$work"
