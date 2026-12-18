#!/bin/bash
# Third batch. B2: Stockfish at 2 s for pairs 26-50 at 2000/2600/2900 (seed = level), so every
# 0.5 s game in the re-rating has a 2 s twin with the same opening and colours. Each level is
# split across two processes (pairs 25-37 and 37-50).
#
#     nohup caffeinate -i scripts/paper_queue3.sh > runs/queue/queue3.log 2>&1 &

cd "$(dirname "$0")/.."
source .venv/bin/activate
export OMP_NUM_THREADS=1
Q=runs/queue
note() { echo "$(date '+%a %H:%M')  $*" | tee -a $Q/status.txt; }

step() {
  local name=$1; shift
  note "START $name"
  if bash -c "$*" > "$Q/$name.log" 2>&1; then note "done  $name"; else note "FAILED $name (see $Q/$name.log)"; fi
}

step B2_stockfish_2s_pairs26_50 "for L in 2000 2600 2900; do
  python src/rating.py --levels \$L --pairs 37 --start-pair 25 --sims 400 --sf-seconds 2 --seed \$L --tag _mate_sf2s_p25_\$L > $Q/B2_\${L}_a.log 2>&1 &
  python src/rating.py --levels \$L --pairs 50 --start-pair 37 --sims 400 --sf-seconds 2 --seed \$L --tag _mate_sf2s_p37_\$L > $Q/B2_\${L}_b.log 2>&1 &
done; wait"

note "queue 3 finished"
