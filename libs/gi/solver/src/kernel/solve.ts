/**
 * The search: walk every block of the space in a fixed slot order, skip the
 * blocks whose interval bound cannot reach the top-N floor, and evaluate the rest
 * `LANES` builds at a time.
 *
 * The split workers decide which filters to hand out (branch and bound with LP
 * bounds); inside one filter the bounds are interval arithmetic over the same
 * graph, cheap enough to apply to every (sands, goblet, circlet, flower) prefix.
 *
 * Slot order: sands, goblet and circlet first (their main stats vary per piece, so
 * fixing them early tightens every bound below), flower and plume last, with plume
 * batched. Stat sums follow the same order (base, then `SLOT_ORDER`), which is not
 * `precompute`'s (base, then `allArtifactSlotKeys`): a value here can differ from
 * GOSolver's by a few ulps, so a caller that reports values re-scores the kept
 * builds with `precompute`.
 *
 * A solve walks (grid, sands, goblet) blocks; each walks circlet, then flower in
 * groups, and queues the surviving (circlet, flower) rows. Queued rows are
 * bounded 128 at a time against the plume range before they are evaluated, which
 * is where most of the skipping happens.
 */
import type { Interval } from './bounds.js'
import { bound, hopeless, makeInterval, setKeyRange } from './bounds.js'
import { Lanes } from './evaluate.js'
import type { Grid } from './grid.js'
import { CIRCLET, FLOWER, GOBLET, PLUME, SANDS } from './grid.js'
import { hopelessLane, Ivl } from './ivl.js'
import { LANES } from './ops.js'
import type { Program } from './program.js'

/** Rows queued before a flush: a multiple of `LANES` keeps the bound passes full. */
const FLUSH = 16 * LANES

export type KernelBuild = { value: number; i: number[] }

/** The problem, compiled and measured: what a solve walks. */
export type Prepared = {
  p: Program
  /** base stats per read key, the sum every build starts from */
  base: Float64Array
  grids: Grid[]
  /** builds the space holds */
  buildsCount: number
}

export type KernelResult = {
  builds: KernelBuild[]
  /** builds the space holds, and how many of them the bounds let through */
  buildsCount: number
  evaluated: number
  /** the floor the search pruned against when it ended */
  floor: number
  ms: number
  /** work per stage, for the caller's logs */
  stages: {
    seedMs: number
    walkMs: number
    blocks: number
    /** rows the circlet stage bounded (one per circlet piece of a surviving block) */
    rows: number
    /** lane passes the circlet stage bounded those rows in */
    rowBlocks: number
    /** pairs (row × batched-slot piece) handed to the batched bound */
    queuedPairs: number
  }
}

/** Assemble a solve's result. */
export function resultOf(
  prep: Prepared,
  solve: Solve,
  t0: number,
  tSeed: number,
  tWalk: number
): KernelResult {
  const tEnd = performance.now()
  return {
    builds: solve.builds(),
    buildsCount: prep.buildsCount,
    evaluated: solve.evaluated,
    floor: solve.floor,
    ms: tEnd - t0,
    stages: {
      seedMs: tWalk - tSeed,
      walkMs: tEnd - tWalk,
      blocks: solve.blocks,
      rows: solve.rows,
      rowBlocks: solve.rowBlocks,
      queuedPairs: solve.queuedPairs,
    },
  }
}

/**
 * One solver's state: its register files, bounds scratch, the rows waiting to be
 * bounded and evaluated, and the top N kept so far. `walkItem` walks one
 * (sands, goblet) block.
 */
export class Solve {
  readonly p: Program
  readonly base: Float64Array
  readonly nk: number
  readonly topN: number
  readonly lanes: Lanes
  readonly iv: Interval
  readonly ivl: Ivl
  /** best first; never longer than `topN` */
  readonly top: KernelBuild[] = []
  floor = Number.NEGATIVE_INFINITY
  evaluated = 0
  /**
   * Blocks walked, rows bounded (`circlet` fixed), the lane passes those rows took
   * and the pairs queued, for the logs.
   */
  blocks = 0
  rows = 0
  rowBlocks = 0
  queuedPairs = 0

  // per-block scratch, reused: walkItem is never reentrant
  private readonly pre2: Float64Array
  private readonly pre3: Float64Array
  private readonly lo: Float64Array
  private readonly hi: Float64Array

  /**
   * Queued (circlet, flower) rows of `grid`, key sums flat: row `r` holds
   * `nk` values at `r * nk`, and its four grid-local indices at `r * 4`. They
   * always belong to `grid`: walking a block of another grid flushes them first.
   */
  private grid: Grid | undefined
  /** circlet lanes filled and not yet bounded, and their (sands, goblet, piece) */
  private lane = 0
  private readonly laneItem = new Int32Array(LANES * 3)
  private readonly keptC = new Int32Array(LANES)
  private pool = new Float64Array(0)
  private rowAt = new Int32Array(0)
  private kept = new Int32Array(0)
  private rowCount = 0

  constructor(prep: Pick<Prepared, 'p' | 'base'>, topN: number) {
    this.p = prep.p
    this.base = prep.base
    this.nk = prep.p.keys.length
    this.topN = topN
    this.lanes = new Lanes(prep.p)
    this.iv = makeInterval(prep.p)
    this.ivl = new Ivl(prep.p)
    this.pre2 = new Float64Array(this.nk)
    this.pre3 = new Float64Array(this.nk)
    this.lo = new Float64Array(this.nk)
    this.hi = new Float64Array(this.nk)
    this.reserve(FLUSH)
  }

  /** Raise the floor; it only ever goes up, so pruning only ever gets cheaper. */
  raise(value: number): void {
    if (value > this.floor) {
      this.floor = value
    }
  }

  builds(): KernelBuild[] {
    return this.top.map((b) => ({ value: b.value, i: [...b.i] }))
  }

  /** Walk every item of one grid in order. */
  walkGrid(g: Grid): void {
    const sands = g.cols[SANDS]!.n
    const goblets = g.cols[GOBLET]!.n
    for (let a = 0; a < sands; a++) {
      for (let b = 0; b < goblets; b++) {
        this.walkItem(g, a, b)
      }
    }
  }

  /** Enumerate one block: sands and goblet fixed, circlet, flower and plume free. */
  walkItem(g: Grid, a: number, b: number): void {
    if (this.grid !== g) {
      this.flush()
      this.grid = g
    }

    const nk = this.nk
    const base = this.base
    const sands = g.cols[SANDS]!
    const goblet = g.cols[GOBLET]!
    const circlet = g.cols[CIRCLET]!
    const pre2 = this.pre2
    const lo = this.lo
    const hi = this.hi

    for (let k = 0; k < nk; k++) {
      pre2[k] = base[k]! + sands.rows[a * nk + k]! + goblet.rows[b * nk + k]!
      lo[k] = pre2[k]! + g.free3.lo[k]!
      hi[k] = pre2[k]! + g.free3.hi[k]!
    }
    this.blocks++
    if (this.cut(lo, hi)) {
      return
    }

    // fixing the circlet leaves flower and the batched slot free. The pieces
    // take one lane each, and a full set of lanes is bounded in one pass: a
    // block holds fewer pieces than `LANES`, so the next block's fill the same
    // pass instead of paying a pass each
    const laneLo = this.ivl.lo
    const laneHi = this.ivl.hi
    for (const run of g.circletGroups) {
      if (run.len > 1) {
        for (let k = 0; k < nk; k++) {
          lo[k] = pre2[k]! + run.lo[k]! + g.free2.lo[k]!
          hi[k] = pre2[k]! + run.hi[k]! + g.free2.hi[k]!
        }
        if (this.cut(lo, hi)) {
          continue
        }
      }
      for (let c = run.first; c < run.first + run.len; c++) {
        if (this.lane === LANES) {
          this.boundCirclet()
        }
        const j = this.lane++
        this.laneItem[j * 3] = a
        this.laneItem[j * 3 + 1] = b
        this.laneItem[j * 3 + 2] = c
        const at = c * nk
        for (let k = 0; k < nk; k++) {
          const sum = pre2[k]! + circlet.rows[at + k]!
          laneLo[k * LANES + j] = sum + g.free2.lo[k]!
          laneHi[k * LANES + j] = sum + g.free2.hi[k]!
        }
      }
    }
  }

  /**
   * Bound the filled circlet lanes, then walk the flower groups of every
   * surviving piece. The lanes are read out before any row is queued, because
   * queueing can flush and a flush reuses the lane registers.
   */
  private boundCirclet(): void {
    const g = this.grid
    const count = this.lane
    this.lane = 0
    if (!g || count === 0) {
      return
    }

    const p = this.p
    this.ivl.run(p)
    this.rowBlocks++
    this.rows += count
    const kept = this.keptC
    let keep = 0
    for (let j = 0; j < count; j++) {
      if (!hopelessLane(p, this.ivl, j, this.floor)) {
        kept[keep++] = j
      }
    }
    if (keep === 0) {
      return
    }

    const nk = this.nk
    const base = this.base
    const sands = g.cols[SANDS]!
    const goblet = g.cols[GOBLET]!
    const circlet = g.cols[CIRCLET]!
    const pre3 = this.pre3
    const lo = this.lo
    const hi = this.hi

    // only a surviving piece's flower groups are walked, in lane order
    for (let x = 0; x < keep; x++) {
      const lane = kept[x]!
      const a = this.laneItem[lane * 3]!
      const b = this.laneItem[lane * 3 + 1]!
      const c = this.laneItem[lane * 3 + 2]!
      for (let k = 0; k < nk; k++) {
        pre3[k] =
          base[k]! +
          sands.rows[a * nk + k]! +
          goblet.rows[b * nk + k]! +
          circlet.rows[c * nk + k]!
      }

      // flower in groups of `GROUP`: one bound skips the rows of a whole run
      for (const group of g.groups) {
        for (let k = 0; k < nk; k++) {
          lo[k] = pre3[k]! + group.lo[k]! + g.free1.lo[k]!
          hi[k] = pre3[k]! + group.hi[k]! + g.free1.hi[k]!
        }
        if (this.cut(lo, hi)) {
          continue
        }
        // the rows of the run are queued as they are; the batched bound in
        // `flush` decides which of them can win, 128 at a time
        for (let d = group.first; d < group.first + group.len; d++) {
          const row = this.rowCount
          if ((row + 1) * nk > this.pool.length) {
            this.reserve(Math.max(FLUSH, row * 2))
          }
          this.rowAt[row * 4] = a
          this.rowAt[row * 4 + 1] = b
          this.rowAt[row * 4 + 2] = c
          this.rowAt[row * 4 + 3] = d
          for (let k = 0; k < nk; k++) {
            this.pool[row * nk + k] =
              pre3[k]! + g.cols[FLOWER]!.rows[d * nk + k]!
          }
          this.rowCount++
          this.queuedPairs += g.cols[PLUME]!.n
        }
      }
      if (this.rowCount >= FLUSH) {
        this.flush()
      }
    }
  }

  /** Set the key slots to a block's ranges and say whether no build in it can win. */
  private cut(lo: Float64Array, hi: Float64Array): boolean {
    setKeyRange(this.p, this.iv, lo, hi)
    bound(this.p, this.iv)
    return hopeless(this.p, this.iv, this.floor)
  }

  /** Grow the row pool and the per-row index and survivor buffers. */
  private reserve(rows: number): void {
    if (rows <= this.pool.length / Math.max(this.nk, 1)) {
      return
    }
    const pool = new Float64Array(rows * this.nk)
    pool.set(this.pool)
    this.pool = pool
    const rowAt = new Int32Array(rows * 4)
    rowAt.set(this.rowAt)
    this.rowAt = rowAt
    this.kept = new Int32Array(rows)
  }

  /**
   * Bound the queued rows 128 at a time against the batched slot's range, then
   * evaluate the survivors with their plume pieces filling the lanes.
   */
  flush(): void {
    // the pending circlet lanes come first: the rows they queue join this flush
    this.boundCirclet()
    const g = this.grid
    if (!g || this.rowCount === 0) {
      this.rowCount = 0
      return
    }

    const p = this.p
    const nk = this.nk
    const floor = this.floor
    const kept = this.kept
    const lo = this.ivl.lo
    const hi = this.ivl.hi
    let keep = 0

    // lane `j` holds row `first + j`'s range for the keys, plume free
    for (let first = 0; first < this.rowCount; first += LANES) {
      const n = Math.min(LANES, this.rowCount - first)
      for (let j = 0; j < n; j++) {
        const at = (first + j) * nk
        for (let k = 0; k < nk; k++) {
          const sum = this.pool[at + k]!
          lo[k * LANES + j] = sum + g.free1.lo[k]!
          hi[k * LANES + j] = sum + g.free1.hi[k]!
        }
      }
      this.ivl.run(p)
      for (let j = 0; j < n; j++) {
        if (!hopelessLane(p, this.ivl, j, floor)) {
          kept[keep++] = first + j
        }
      }
    }

    this.evaluate(g, kept, keep)
    this.rowCount = 0
  }

  /** Fill the lanes from the surviving rows' plume pieces and score the batch. */
  private evaluate(g: Grid, kept: Int32Array, keep: number): void {
    const nk = this.nk
    const nLast = g.cols[PLUME]!.n
    const batch = g.batch
    const data = this.lanes.data
    const laneRow = new Int32Array(LANES)
    const laneLast = new Int32Array(LANES)
    let lane = 0

    for (let r = 0; r < keep; r++) {
      const row = kept[r]!
      const at = row * nk
      let i = 0
      while (i < nLast) {
        const run = Math.min(nLast - i, LANES - lane)
        // one key's stretch of the transposed column is contiguous
        for (let k = 0; k < nk; k++) {
          const sum = this.pool[at + k]!
          const col = k * nLast + i
          const to = k * LANES + lane
          for (let x = 0; x < run; x++) {
            data[to + x] = sum + batch[col + x]!
          }
        }
        for (let x = 0; x < run; x++) {
          laneRow[lane + x] = row
          laneLast[lane + x] = i + x
        }
        lane += run
        i += run
        if (lane === LANES) {
          this.score(g, laneRow, laneLast, lane)
          lane = 0
        }
      }
    }
    if (lane > 0) {
      this.score(g, laneRow, laneLast, lane)
    }
  }

  private score(
    g: Grid,
    laneRow: Int32Array,
    laneLast: Int32Array,
    lane: number
  ): void {
    const p = this.p
    // lanes past `lane` hold the previous batch's values; the graph runs over all
    // of them, which costs a few lanes and keeps the loops full
    this.lanes.eval(p)
    this.evaluated += lane
    const data = this.lanes.data
    const objective = p.objective * LANES
    const weakest = this.weakest()
    for (let j = 0; j < lane; j++) {
      const value = data[objective + j]!
      // below the weakest build kept so far: no constraint check, no index mapping.
      // Written as a failed `>=` so a NaN fails it too, as it does in GOSolver
      if (!(value >= weakest)) {
        continue
      }
      let ok = true
      for (const c of p.constraints) {
        if (!(data[c.slot * LANES + j]! >= c.min)) {
          ok = false
          break
        }
      }
      if (!ok) {
        continue
      }
      const row = laneRow[j]! * 4
      const c = this.rowAt[row + 2]!
      const d = this.rowAt[row + 3]!
      const i = [0, 0, 0, 0, 0]
      i[SANDS] = g.cols[SANDS]!.back[this.rowAt[row]!]!
      i[GOBLET] = g.cols[GOBLET]!.back[this.rowAt[row + 1]!]!
      i[CIRCLET] = g.cols[CIRCLET]!.back[c]!
      i[FLOWER] = g.cols[FLOWER]!.back[d]!
      i[PLUME] = g.cols[PLUME]!.back[laneLast[j]!]!
      this.offer(value, i)
    }
  }

  /** The value a build has to beat to enter the top N (or -inf while it is short). */
  private weakest(): number {
    return this.top.length === this.topN
      ? this.top[this.top.length - 1]!.value
      : Number.NEGATIVE_INFINITY
  }

  /** Rank a build against the top N. */
  private offer(value: number, i: number[]): void {
    if (!(value >= this.weakest())) {
      return
    }
    const top = this.top
    // best first; equal values by artifact indices ascending, so which tied build
    // is kept does not depend on the order the search met them in
    let at = top.length
    while (at > 0) {
      const other = top[at - 1]!
      if (
        other.value > value ||
        (other.value === value && compare(i, other.i) > 0)
      ) {
        break
      }
      at--
    }
    top.splice(at, 0, { value, i })
    if (top.length > this.topN) {
      top.pop()
    }
    if (top.length === this.topN) {
      this.raise(top[this.top.length - 1]!.value)
    }
  }
}

function compare(a: readonly number[], b: readonly number[]): number {
  for (let s = 0; s < a.length; s++) {
    if (a[s]! !== b[s]!) {
      return a[s]! - b[s]!
    }
  }
  return 0
}
