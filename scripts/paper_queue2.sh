#!/bin/bash
# Second batch, added after the first results. Waits for paper_queue.sh to finish, then runs
# its steps one at a time, same rules as the first queue.
#
#     nohup caffeinate -i scripts/paper_queue2.sh > runs/queue/queue2.log 2>&1 &

cd "$(dirname "$0")/.."
source .venv/bin/activate
export OMP_NUM_THREADS=1
Q=runs/queue
note() { echo "$(date '+%a %H:%M')  $*" | tee -a $Q/status.txt; }

note "queue 2 added; waiting for queue 1 to finish"
while pgrep -f "scripts/paper_queue.sh" > /dev/null; do sleep 60; done

step() {
  local name=$1; shift
  note "START $name"
  if bash -c "$*" > "$Q/$name.log" 2>&1; then note "done  $name"; else note "FAILED $name (see $Q/$name.log)"; fi
}

# F: KRK failed 19/50 at 400 sims, all draws (mostly the 50-move rule). Same 50 positions with
# more thinking: is it search depth or missing knowledge?
step F_krk_more_sims "for s in 1600 3200; do
  python src/endgames.py --kind KRK --mate-rule on --n 50 --sims \$s > $Q/F_KRK_s\$s.log 2>&1 & done; wait"

# G: puzzle themes at 1600 sims. Which themes does extra thinking help most?
step G_puzzle_themes_1600 "python src/puzzle_themes.py --per-theme 100 --sims 1600 --workers 7"

note "queue 2 finished"
