#!/bin/bash
# Runs the paper's tests back to back, never two at once (Stockfish plays on a clock, so sharing
# the CPU would weaken it and skew results). Waits for any rating run already going to finish.
# Progress: runs/queue/status.txt. Each step's output: runs/queue/<step>.log.
#
#     nohup caffeinate -i scripts/paper_queue.sh > runs/queue/queue.log 2>&1 &

cd "$(dirname "$0")/.."
source .venv/bin/activate
export OMP_NUM_THREADS=1   # each bot process uses one core; parallelism comes from running several
Q=runs/queue
mkdir -p $Q
note() { echo "$(date '+%a %H:%M')  $*" | tee -a $Q/status.txt; }

note "queue started; waiting for test 2 (rating runs) to finish"
while pgrep -f "src/rating.py" > /dev/null; do sleep 60; done

step() {  # step <name> <command...>
  local name=$1; shift
  note "START $name"
  if bash -c "$*" > "$Q/$name.log" 2>&1; then note "done  $name"; else note "FAILED $name (see $Q/$name.log)"; fi
}

# A: grade every bot move of the 500 re-rating games (8 processes).
step A_move_quality "python src/move_quality.py --workers 8"

# 5: endgame conversion, KQK / KRK / KPK, mate rule on and off (6 processes).
step 5_endgames "for k in KQK KRK KPK; do for r in on off; do
  python src/endgames.py --kind \$k --mate-rule \$r --n 50 > $Q/5_endgames_\${k}_\$r.log 2>&1 & done; done; wait"

# E: puzzles by tactic theme (7 processes).
step E_puzzle_themes "python src/puzzle_themes.py --per-theme 100 --workers 7"

# C: ablation, the full bot vs itself with the value head off, and with the policy head off (2 processes).
step C_ablation "python src/match.py --a search:400 --b novalue:400 --pairs 25 > $Q/C_novalue.log 2>&1 &
  python src/match.py --a search:400 --b nopolicy:400 --pairs 25 > $Q/C_nopolicy.log 2>&1 & wait"

# B: is Stockfish's squeezed scale caused by its short thinking time? Same levels at 2 s/move (3 processes).
step B_stockfish_2s "for L in 2000 2600 2900; do
  python src/rating.py --levels \$L --pairs 25 --sims 400 --sf-seconds 2 --seed \$L --tag _mate_sf2s_\$L > $Q/B_\$L.log 2>&1 & done; wait"

note "queue finished"
