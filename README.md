# Nonogram Solver

[![make.fun bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Yuu078/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Yuu078/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A deterministic nonogram solver written in plain TypeScript for Node 22, using only the standard library. It reads ten puzzles in one run and solves each with exact line propagation: a small automaton walks every line's block clues forward and backward, and the intersection of all consistent placements reveals the cells that are forced. When propagation alone cannot finish a puzzle, a deterministic depth-first search takes over, branching on the line with the fewest remaining placements and backtracking on contradiction. All work budgets are counted in search nodes and line solves, never in wall-clock time, so two runs on the same input produce byte-identical output. Every instance always gets a valid solution file, even if its search budget runs out.

## Run it

```sh
node main.ts
```

It reads puzzles from `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`), one `#` / `.` grid per puzzle.

<sub>Entered on [make.fun](https://make.fun/?ref=pd4x8eme&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
