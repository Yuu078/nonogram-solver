// Nonogram solver.
//
// Deterministic: exact line propagation (forward/backward reachability
// over a small block automaton, intersected to find forced cells),
// full probing (tentatively set a cell, propagate, and keep the
// opposite value when the tentative one contradicts), plus depth-first
// search that branches on placements of the line with the fewest
// remaining placements, or on a single cell when there are too many.
// Work budgets are counted in line solves, never in wall-clock time,
// so two runs on the same input are byte-identical.
//
// Usage: node main.ts
//   Reads  /input/<id>/puzzle.txt  (or $MAKEFUN_INPUT_DIR)
//   Writes /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR)

import * as fs from "node:fs";
import * as path from "node:path";

const INPUT_DIR: string = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR: string = process.env.MAKEFUN_OUTPUT_DIR || "/output";

// Deterministic work budgets (operation counts, never wall time).
const MAX_DFS_NODES_PER_INSTANCE = 100000;
const COUNT_CAP = 100000;
const ENUM_CAP = 64;

// Per-instance line-solve budget by puzzle area; the total cap keeps
// the whole set inside the shared wall on a slow core.
function instanceBudget(cells: number): number {
  if (cells <= 900) return 60000;
  if (cells <= 2500) return 95000;
  return 32000;
}
const MAX_LINE_SOLVES_TOTAL = 560000;

let totalLineSolves = 0;

// Exact line solver. State = (block index b, current run length r).
// For one line it reports which cells are forced in every placement
// consistent with the known cells, and how many such placements exist
// (capped). A line with zero placements is a contradiction.
class LineSolver {
  f: Uint8Array;
  bw: Uint8Array;
  cnt: Float64Array;
  t0: Int32Array;
  t1: Int32Array;
  forced: Int8Array;

  constructor(maxN: number, maxS: number) {
    this.f = new Uint8Array((maxN + 1) * maxS);
    this.bw = new Uint8Array((maxN + 1) * maxS);
    this.cnt = new Float64Array((maxN + 1) * maxS);
    this.t0 = new Int32Array(maxS);
    this.t1 = new Int32Array(maxS);
    this.forced = new Int8Array(maxN);
  }

  forcedCells(): Int8Array {
    return this.forced;
  }

  buildTransitions(n: number, clue: number[]): number {
    const k = clue.length;
    let cmax = 0;
    for (const c of clue) if (c > cmax) cmax = c;
    const stride = cmax + 1;
    const S = (k + 1) * stride;
    const t0 = this.t0;
    const t1 = this.t1;
    for (let b = 0; b <= k; b++) {
      for (let r = 0; r <= cmax; r++) {
        const s = b * stride + r;
        let n0 = -1;
        let n1 = -1;
        const valid = r === 0 || (b < k && r <= clue[b]);
        if (valid) {
          if (b < k) {
            if (r === 0) n1 = b * stride + 1;
            else if (r < clue[b]) n1 = b * stride + (r + 1);
          }
          if (r === 0) n0 = b * stride;
          else if (r === clue[b]) n0 = (b + 1) * stride;
        }
        t0[s] = n0;
        t1[s] = n1;
      }
    }
    return S;
  }

  // Count placements consistent with known cells, clamped at cap.
  // One forward pass; states unreachable from the start contribute 0.
  countOnly(n: number, clue: number[], known: Int8Array, cap: number): number {
    const k = clue.length;
    let cmax = 0;
    for (const c of clue) if (c > cmax) cmax = c;
    const stride = cmax + 1;
    const S = this.buildTransitions(n, clue);
    const cnt = this.cnt;
    const t0 = this.t0;
    const t1 = this.t1;
    cnt.fill(0, 0, (n + 1) * S);
    cnt[0] = 1;
    for (let i = 0; i < n; i++) {
      const base = i * S;
      const nbase = (i + 1) * S;
      const kv = known[i];
      for (let s = 0; s < S; s++) {
        const c = cnt[base + s];
        if (c === 0) continue;
        if (kv !== 1) {
          const ns = t0[s];
          if (ns >= 0) {
            let v = cnt[nbase + ns] + c;
            if (v > cap) v = cap;
            cnt[nbase + ns] = v;
          }
        }
        if (kv !== 0) {
          const ns = t1[s];
          if (ns >= 0) {
            let v = cnt[nbase + ns] + c;
            if (v > cap) v = cap;
            cnt[nbase + ns] = v;
          }
        }
      }
    }
    let count = cnt[n * S + k * stride];
    if (k >= 1) {
      count += cnt[n * S + (k - 1) * stride + clue[k - 1]];
      if (count > cap) count = cap;
    }
    return count;
  }

  solve(n: number, clue: number[], known: Int8Array): { ok: boolean } {
    const k = clue.length;
    let cmax = 0;
    for (const c of clue) if (c > cmax) cmax = c;
    const stride = cmax + 1;
    const S = this.buildTransitions(n, clue);
    const f = this.f;
    const bw = this.bw;
    const t0 = this.t0;
    const t1 = this.t1;

    // Forward reachability.
    f.fill(0, 0, (n + 1) * S);
    f[0] = 1;
    for (let i = 0; i < n; i++) {
      const base = i * S;
      const nbase = (i + 1) * S;
      const kv = known[i];
      for (let s = 0; s < S; s++) {
        if (f[base + s] === 0) continue;
        if (kv !== 1) {
          const ns = t0[s];
          if (ns >= 0) f[nbase + ns] = 1;
        }
        if (kv !== 0) {
          const ns = t1[s];
          if (ns >= 0) f[nbase + ns] = 1;
        }
      }
    }

    // Backward reachability (can still complete to an end state).
    // Two accepting states at position n: all blocks done and closed
    // (k, 0), and the last block finished exactly at the final cell
    // (k-1, clue[k-1]) with no trailing separator needed.
    bw.fill(0, 0, (n + 1) * S);
    bw[n * S + k * stride] = 1;
    if (k >= 1) {
      bw[n * S + (k - 1) * stride + clue[k - 1]] = 1;
    }
    for (let i = n - 1; i >= 0; i--) {
      const base = i * S;
      const nbase = (i + 1) * S;
      const kv = known[i];
      for (let s = 0; s < S; s++) {
        let ok = false;
        if (kv !== 1) {
          const ns = t0[s];
          if (ns >= 0 && bw[nbase + ns] === 1) ok = true;
        }
        if (!ok && kv !== 0) {
          const ns = t1[s];
          if (ns >= 0 && bw[nbase + ns] === 1) ok = true;
        }
        bw[base + s] = ok ? 1 : 0;
      }
    }

    // Intersect: a cell is forced when only one value occurs on a
    // reachable-and-completable path through it.
    const forced = this.forced;
    let contradiction = false;
    for (let i = 0; i < n; i++) {
      const base = i * S;
      const nbase = (i + 1) * S;
      const kv = known[i];
      let can0 = false;
      let can1 = false;
      for (let s = 0; s < S; s++) {
        if (f[base + s] === 0 || bw[base + s] === 0) continue;
        if (kv !== 1) {
          const ns = t0[s];
          if (ns >= 0 && bw[nbase + ns] === 1) can0 = true;
        }
        if (kv !== 0) {
          const ns = t1[s];
          if (ns >= 0 && bw[nbase + ns] === 1) can1 = true;
        }
        if (can0 && can1) break;
      }
      if (!can0 && !can1) {
        contradiction = true;
        break;
      }
      forced[i] = can1 && !can0 ? 1 : can0 && !can1 ? 0 : -1;
    }
    return { ok: !contradiction };
  }
}

// Solver for one puzzle instance.
class Instance {
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  ls: LineSolver;
  lineKnown: Int8Array;
  lineSolves = 0;
  lineBudget: number;
  activeCap: number;
  cellFirst = false;
  dfsNodes = 0;
  budgetHit = false;
  solution: Int8Array | null = null;

  constructor(W: number, H: number, rowClues: number[][], colClues: number[][]) {
    this.W = W;
    this.H = H;
    this.rowClues = rowClues;
    this.colClues = colClues;
    let maxS = 1;
    for (const c of rowClues.concat(colClues)) {
      let cmax = 0;
      for (const v of c) if (v > cmax) cmax = v;
      const S = (c.length + 1) * (cmax + 1);
      if (S > maxS) maxS = S;
    }
    this.ls = new LineSolver(Math.max(W, H), maxS);
    this.lineKnown = new Int8Array(Math.max(W, H));
    this.lineBudget = instanceBudget(W * H);
    this.activeCap = this.lineBudget;
  }

  isSolved(grid: Int8Array): boolean {
    for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
    return true;
  }

  overBudget(): boolean {
    return this.lineSolves >= this.activeCap || totalLineSolves >= MAX_LINE_SOLVES_TOTAL;
  }

  // Worklist propagation seeded with the given dirty lines (ids:
  // 0..H-1 rows, H..H+W-1 columns); null seeds every line.
  // Returns 0 = ok, 1 = contradiction, 2 = budget.
  propagate(grid: Int8Array, dirty: number[] | null): number {
    const H = this.H;
    const W = this.W;
    const total = H + W;
    const inQ = new Uint8Array(total);
    const queue: number[] = [];
    if (dirty === null) {
      for (let l = 0; l < total; l++) {
        queue.push(l);
        inQ[l] = 1;
      }
    } else {
      for (const l of dirty) {
        if (inQ[l] === 0) {
          queue.push(l);
          inQ[l] = 1;
        }
      }
    }
    while (queue.length > 0) {
      const l = queue.pop();
      if (l === undefined) break;
      inQ[l] = 0;
      if (this.overBudget()) {
        this.budgetHit = true;
        return 2;
      }
      const isRow = l < H;
      const idx = isRow ? l : l - H;
      const n = isRow ? W : H;
      const clue = isRow ? this.rowClues[idx] : this.colClues[idx];
      const known = this.lineKnown;
      for (let i = 0; i < n; i++) {
        known[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
      }
      this.lineSolves++;
      totalLineSolves++;
      const res = this.ls.solve(n, clue, known);
      if (!res.ok) return 1;
      const forced = this.ls.forcedCells();
      for (let i = 0; i < n; i++) {
        const fv = forced[i];
        if (fv === -1) continue;
        const gi = isRow ? idx * W + i : i * W + idx;
        if (grid[gi] === -1) {
          grid[gi] = fv;
          const other = isRow ? H + i : i;
          if (inQ[other] === 0) {
            queue.push(other);
            inQ[other] = 1;
          }
        }
      }
    }
    return 0;
  }

  // Tentatively set one cell and propagate on a scratch copy.
  // Returns the propagated trial grid and a status:
  // 0 = consistent, 1 = contradiction, 2 = budget.
  testCell(grid: Int8Array, gi: number, v: number): { st: number; grid: Int8Array } {
    const trial = grid.slice();
    trial[gi] = v;
    const y = (gi / this.W) | 0;
    const x = gi - y * this.W;
    const st = this.propagate(trial, [y, this.H + x]);
    return { st, grid: trial };
  }

  // Full probing: for each unknown cell, try both values with full
  // propagation. A value that contradicts is ruled out and the whole
  // surviving trial grid is adopted; when both values survive, the
  // cells both trials agree on are forced. Repeats until a full pass
  // yields nothing new. Soft-capped per call so a node can stop
  // probing and still branch; the grid stays consistent throughout.
  // Returns 0 = ok, 1 = contradiction, 2 = budget, 3 = probe cap.
  probe(grid: Int8Array, softCap: number): number {
    const W = this.W;
    const H = this.H;
    const startSolves = this.lineSolves;
    let progress = true;
    while (progress) {
      progress = false;
      if (this.isSolved(grid)) return 0;
      // Order unknown cells by the tightness of their two lines
      // (fewest unknowns first): contradictions surface early there.
      const rowU = new Int32Array(H);
      const colU = new Int32Array(W);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          if (grid[y * W + x] === -1) { rowU[y]++; colU[x]++; }
        }
      }
      const cells: number[] = [];
      for (let gi = 0; gi < grid.length; gi++) {
        if (grid[gi] === -1) cells.push(gi);
      }
      cells.sort((a, b) => {
        const ay = (a / W) | 0; const ax = a - ay * W;
        const by = (b / W) | 0; const bx = b - by * W;
        return Math.min(rowU[ay], colU[ax]) - Math.min(rowU[by], colU[bx]);
      });
      for (const gi of cells) {
        if (grid[gi] !== -1) continue;
        if (this.lineSolves - startSolves >= softCap) return 3;
        const a = this.testCell(grid, gi, 1);
        if (a.st === 2) return 2;
        const b = this.testCell(grid, gi, 0);
        if (b.st === 2) return 2;
        if (a.st === 1 && b.st === 1) return 1;
        if (a.st === 0 && this.isSolved(a.grid)) {
          grid.set(a.grid);
          return 0;
        }
        if (b.st === 0 && this.isSolved(b.grid)) {
          grid.set(b.grid);
          return 0;
        }
        let changed = false;
        if (a.st === 1) {
          grid.set(b.grid);
          changed = true;
        } else if (b.st === 1) {
          grid.set(a.grid);
          changed = true;
        } else {
          // Both consistent: force the cells both trials agree on.
          const dirtySet = new Set<number>();
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === -1 && a.grid[i] !== -1 && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              const y = (i / W) | 0;
              const x = i - y * W;
              dirtySet.add(y);
              dirtySet.add(H + x);
              changed = true;
            }
          }
          if (changed) {
            const st = this.propagate(grid, [...dirtySet]);
            if (st !== 0) return st;
          }
        }
        if (changed) {
          progress = true;
          if (this.isSolved(grid)) return 0;
        }
      }
    }
    return 0;
  }

  lineCells(isRow: boolean, idx: number, grid: Int8Array): Int8Array {
    const n = isRow ? this.W : this.H;
    const known = this.lineKnown;
    for (let i = 0; i < n; i++) {
      known[i] = isRow ? grid[idx * this.W + i] : grid[i * this.W + idx];
    }
    return known;
  }

  // Pick the line with the fewest placements (>1) among lines that
  // still have unknown cells; counts are computed on demand, capped
  // at the best count seen so far. When every count clamps at the
  // cap (huge lines), fall back to the first line with unknowns.
  chooseLine(grid: Int8Array): { isRow: boolean; idx: number; n: number; clue: number[]; count: number } | null {
    let best: { isRow: boolean; idx: number; n: number; clue: number[]; count: number } | null = null;
    let bestCount = COUNT_CAP;
    let fallback: { isRow: boolean; idx: number; n: number; clue: number[]; count: number } | null = null;
    for (let y = 0; y < this.H; y++) {
      let unknown = false;
      for (let x = 0; x < this.W; x++) {
        if (grid[y * this.W + x] === -1) { unknown = true; break; }
      }
      if (!unknown) continue;
      const known = this.lineCells(true, y, grid);
      this.lineSolves++;
      totalLineSolves++;
      const c = this.ls.countOnly(this.W, this.rowClues[y], known, bestCount);
      if (fallback === null) fallback = { isRow: true, idx: y, n: this.W, clue: this.rowClues[y], count: c };
      if (c > 1 && c < bestCount) {
        bestCount = c;
        best = { isRow: true, idx: y, n: this.W, clue: this.rowClues[y], count: c };
      }
    }
    for (let x = 0; x < this.W; x++) {
      let unknown = false;
      for (let y = 0; y < this.H; y++) {
        if (grid[y * this.W + x] === -1) { unknown = true; break; }
      }
      if (!unknown) continue;
      const known = this.lineCells(false, x, grid);
      this.lineSolves++;
      totalLineSolves++;
      const c = this.ls.countOnly(this.H, this.colClues[x], known, bestCount);
      if (fallback === null) fallback = { isRow: false, idx: x, n: this.H, clue: this.colClues[x], count: c };
      if (c > 1 && c < bestCount) {
        bestCount = c;
        best = { isRow: false, idx: x, n: this.H, clue: this.colClues[x], count: c };
      }
    }
    return best !== null ? best : fallback;
  }

  // Enumerate placements of one line consistent with its known cells,
  // up to cap placements.
  enumerate(n: number, clue: number[], known: Int8Array, cap: number): Int8Array[] {
    const out: Int8Array[] = [];
    const cur = new Int8Array(n);
    const suffixMin = new Array<number>(clue.length + 1).fill(0);
    for (let j = clue.length - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1] + clue[j] + 1;
    const rec = (pos: number, bi: number): void => {
      if (out.length >= cap) return;
      if (bi === clue.length) {
        for (let i = pos; i < n; i++) {
          if (known[i] === 1) return;
          cur[i] = 0;
        }
        out.push(cur.slice());
        return;
      }
      const block = clue[bi];
      for (let s = pos; s <= n - suffixMin[bi] + 1; s++) {
        let ok = true;
        for (let i = pos; i < s; i++) {
          if (known[i] === 1) { ok = false; break; }
          cur[i] = 0;
        }
        if (!ok) break;
        for (let i = s; i < s + block; i++) {
          if (known[i] === 0) { ok = false; break; }
          cur[i] = 1;
        }
        if (!ok) continue;
        if (bi + 1 < clue.length) {
          const sep = s + block;
          if (known[sep] === 1) continue;
          cur[sep] = 0;
          rec(sep + 1, bi + 1);
        } else {
          let ok2 = true;
          for (let i = s + block; i < n; i++) {
            if (known[i] === 1) { ok2 = false; break; }
            cur[i] = 0;
          }
          if (ok2) out.push(cur.slice());
        }
        if (out.length >= cap) return;
      }
    };
    rec(0, 0);
    return out;
  }

  // Perpendicular line ids touched by setting one line's cells.
  perpLines(isRow: boolean, n: number): number[] {
    const out: number[] = [];
    if (isRow) {
      for (let x = 0; x < n; x++) out.push(this.H + x);
    } else {
      for (let y = 0; y < n; y++) out.push(y);
    }
    return out;
  }

  dfs(grid: Int8Array, dirty: number[] | null, depth: number): boolean {
    this.dfsNodes++;
    if (this.dfsNodes > MAX_DFS_NODES_PER_INSTANCE) {
      this.budgetHit = true;
      return false;
    }
    let st = this.propagate(grid, dirty);
    if (st !== 0) return false;
    if (depth === 0) {
      const cap = Math.min(50000, Math.floor(this.activeCap * 0.4));
      st = this.probe(grid, cap);
      if (st === 1 || st === 2) return false;
    }
    if (this.isSolved(grid)) {
      this.solution = grid.slice();
      return true;
    }
    const choice = this.chooseLine(grid);
    if (choice === null) return false;
    const W = this.W;
    const known = this.lineCells(choice.isRow, choice.idx, grid);
    if (!this.cellFirst) {
      const placements = this.enumerate(choice.n, choice.clue, known, ENUM_CAP + 1);
      if (placements.length === 0) return false;
      if (placements.length <= ENUM_CAP) {
        const seed = choice.isRow ? [choice.idx, ...this.perpLines(true, choice.n)] : [this.H + choice.idx, ...this.perpLines(false, choice.n)];
        for (const p of placements) {
          const child = grid.slice();
          for (let i = 0; i < choice.n; i++) {
            const gi = choice.isRow ? choice.idx * W + i : i * W + choice.idx;
            child[gi] = p[i];
          }
          if (this.dfs(child, seed, depth + 1)) return true;
          if (this.budgetHit) return false;
        }
        return false;
      }
    }
    // Branch on the first unknown cell of the line (the only branch
    // in cellFirst mode, and the fallback when a line has too many
    // placements to enumerate).
    let cell = -1;
    for (let i = 0; i < choice.n; i++) {
      if (known[i] === -1) { cell = i; break; }
    }
    if (cell === -1) return false;
    const gi = choice.isRow ? choice.idx * W + cell : cell * W + choice.idx;
    const y = (gi / W) | 0;
    const x = gi - y * W;
    for (const v of [1, 0]) {
      const child = grid.slice();
      child[gi] = v;
      if (this.dfs(child, [y, this.H + x], depth + 1)) return true;
      if (this.budgetHit) return false;
    }
    return false;
  }

  solve(): Int8Array {
    // Attempt 1: line-placement branching on 55% of the budget.
    // Attempt 2 (only when attempt 1 exhausts without solving):
    // a fresh grid searched by single-cell branching on the rest of
    // the budget — a different path order cracks different draws.
    let grid = new Int8Array(this.W * this.H).fill(-1);
    this.budgetHit = false;
    this.dfsNodes = 0;
    this.lineSolves = 0;
    this.cellFirst = false;
    this.activeCap = Math.floor(this.lineBudget * 0.55);
    if (!this.overBudget()) {
      this.dfs(grid, null, 0);
    }
    if (this.solution === null && totalLineSolves < MAX_LINE_SOLVES_TOTAL) {
      grid = new Int8Array(this.W * this.H).fill(-1);
      this.budgetHit = false;
      this.dfsNodes = 0;
      this.cellFirst = true;
      this.activeCap = this.lineBudget;
      if (!this.overBudget()) {
        this.dfs(grid, null, 0);
      }
    }
    if (this.solution !== null) return this.solution;
    return grid;
  }
}

function parsePuzzle(text: string): { W: number; H: number; rowClues: number[][]; colClues: number[][] } {
  const lines = text.split(/\r?\n/);
  const first = lines[0].trim().split(/\s+/);
  const W = parseInt(first[0], 10);
  const H = parseInt(first[1], 10);
  const parseClue = (line: string | undefined): number[] => {
    if (line === undefined) return [];
    const t = line.trim();
    if (t === "") return [];
    return t.split(/\s+/).map((x) => parseInt(x, 10));
  };
  const rowClues: number[][] = [];
  for (let y = 0; y < H; y++) rowClues.push(parseClue(lines[1 + y]));
  const colClues: number[][] = [];
  for (let x = 0; x < W; x++) colClues.push(parseClue(lines[1 + H + x]));
  return { W, H, rowClues, colClues };
}

function main(): void {
  let ids: string[] = [];
  try {
    ids = fs
      .readdirSync(INPUT_DIR)
      .filter((e) => {
        if (!/^i\d+$/.test(e)) return false;
        try {
          return fs.statSync(path.join(INPUT_DIR, e)).isDirectory();
        } catch {
          return false;
        }
      })
      .sort();
  } catch {
    ids = [];
  }
  if (ids.length === 0) {
    for (let i = 1; i <= 10; i++) ids.push("i" + String(i).padStart(3, "0"));
  }
  for (const id of ids) {
    const puzzlePath = path.join(INPUT_DIR, id, "puzzle.txt");
    let text: string;
    try {
      text = fs.readFileSync(puzzlePath, "utf8");
    } catch {
      continue;
    }
    const parsed = parsePuzzle(text);
    const inst = new Instance(parsed.W, parsed.H, parsed.rowClues, parsed.colClues);
    const solved = inst.solve();
    const outDir = path.join(OUTPUT_DIR, id);
    fs.mkdirSync(outDir, { recursive: true });
    const linesOut: string[] = [];
    for (let y = 0; y < parsed.H; y++) {
      let row = "";
      for (let x = 0; x < parsed.W; x++) {
        row += solved[y * parsed.W + x] === 1 ? "#" : ".";
      }
      linesOut.push(row);
    }
    fs.writeFileSync(path.join(outDir, "solution.txt"), linesOut.join("\n") + "\n", "utf8");
  }
}

main();
