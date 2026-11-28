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
import { bound, hopeless, makeInterval } from './bounds.js'
import { intervalsFor, liveEnds } from './codegen.js'
import { Lanes } from './evaluate.js'
import type { Facts } from './facts.js'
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
  /** what holds in every block of the solve, for the interval passes */
  facts?: Facts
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
    /** scalar bounds (blocks, circlet runs, flower groups) */
    cuts: number
    /** lane passes the row stage bounded its rows in */
    rowPasses: number
    /** lane passes the group stage bounded flower groups in */
    groupPasses: number
    /** lane passes the plume stage bounded (row, plume group) pairs in */
    plumePasses: number
    /** the floor the seed climb reached, NaN without one */
    seedFloor: number
  }
}

/** Assemble a solve's result. */
export function resultOf(
  prep: Pick<Prepared, 'buildsCount'>,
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
      cuts: solve.cuts,
      rowPasses: solve.rowPasses,
      groupPasses: solve.groupPasses,
      plumePasses: solve.plumePasses,
      seedFloor: solve.seedFloor,
    },
  }
}

/** A solve's register files: everything sized by its program alone. */
type Registers = {
  lanes: Lanes
  iv: Interval
  ivl: Ivl
  rowIvl: Ivl
  groupIvl: Ivl
  plumeIvl: Ivl
}

/**
 * Register files of finished solves, by program shape: the slot count and the
 * constants, since every other slot is written before it is read. A worker
 * solves filter after filter of one graph, and allocating and filling five
 * buffers of `slots * LANES` per filter is most of what a small filter costs.
 */
const SPARE = new Map<string, Registers[]>()
/** Shapes kept at most: a worker's graphs, not every graph it ever met. */
const SPARE_SHAPES = 8

function shapeOf(p: Program): string {
  const consts = p.consts.map(
    (c) => `${c.slot}:${Object.is(c.value, -0) ? '-0' : c.value}`
  )
  return `${p.slots}|${consts.join(',')}`
}

function registersFor(p: Program, shape: string): Registers {
  return (
    SPARE.get(shape)?.pop() ?? {
      lanes: new Lanes(p),
      iv: makeInterval(p),
      ivl: new Ivl(p),
      rowIvl: new Ivl(p),
      groupIvl: new Ivl(p),
      plumeIvl: new Ivl(p),
    }
  )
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
  cuts = 0
  rowPasses = 0
  groupPasses = 0
  /** the floor the seed climb reached, NaN without one, for the logs */
  seedFloor = Number.NaN

  // per-block scratch, reused: walkItem is never reentrant
  private readonly pre2: Float64Array
  private readonly pre3: Float64Array

  /**
   * The grid the pending lanes and survivors belong to: walking a block of
   * another grid flushes them first.
   */
  private grid: Grid | undefined
  /** circlet lanes filled and not yet bounded, and their (sands, goblet, piece) */
  private lane = 0
  private readonly laneItem = new Int32Array(LANES * 3)
  private readonly keptC = new Int32Array(LANES)
  /**
   * Queued (circlet, flower) rows, one lane each, with the batched slot's range
   * already added: bounded `LANES` at a time, so a row's sums are written once,
   * where the bound reads them. `rowItem` holds each lane's four grid-local
   * indices.
   */
  readonly rowIvl: Ivl
  /**
   * Flower groups of surviving circlet pieces, one lane each: (piece, group)
   * pairs bounded `LANES` at a time before their rows are queued. `groupItem`
   * holds each lane's (sands, goblet, circlet, group).
   */
  readonly groupIvl: Ivl
  /**
   * (surviving row, plume group) pairs, one lane each, bounded `LANES` at a time
   * so only the plume groups that can win are evaluated. `plumeItem` holds each
   * lane's (row, group).
   */
  readonly plumeIvl: Ivl
  private plumeLane = 0
  private readonly plumeItem = new Int32Array(LANES * 2)
  /** plume group passes, for the logs */
  plumePasses = 0
  /** the evaluator's lanes filled and not yet scored, and each lane's (row, plume) */
  private evalLane = 0
  private readonly evalRow = new Int32Array(LANES)
  private readonly evalLast = new Int32Array(LANES)
  private groupLane = 0
  private readonly groupItem = new Int32Array(LANES * 4)
  private readonly keptG = new Int32Array(LANES)
  /** the group stage's own sums: it can run while the circlet stage holds `pre3` */
  private readonly preG: Float64Array
  private rowLane = 0
  private readonly rowItem = new Int32Array(LANES * 4)
  /** rows queued since the last evaluation, which runs every `FLUSH` of them */
  private queued = 0
  /**
   * Rows that survived their bound, waiting to be evaluated: key sums flat at
   * `r * nk`, indices at `r * 4`. Few rows survive, so their sums are summed
   * again here rather than kept for every queued row.
   */
  private pool = new Float64Array(0)
  private rowAt = new Int32Array(0)
  private survivors = 0

  private readonly shape: string
  /** the interval pass, generated for the solve's facts */
  private readonly intervals: (lo: Float64Array, hi: Float64Array) => void
  /**
   * Per key, whether the pass reads its low end: the lanes leave the others
   * unwritten. All keys without facts, where the generic pass reads every end.
   */
  private readonly keyLo: Uint8Array

  constructor(prep: Pick<Prepared, 'p' | 'base' | 'facts'>, topN: number) {
    this.p = prep.p
    this.intervals = intervalsFor(prep.p, prep.facts)
    this.keyLo =
      prep.facts === undefined
        ? new Uint8Array(prep.p.keys.length).fill(1)
        : liveEnds(prep.p, prep.facts).lo.slice(0, prep.p.keys.length)
    this.base = prep.base
    this.nk = prep.p.keys.length
    this.topN = topN
    this.shape = shapeOf(prep.p)
    const registers = registersFor(prep.p, this.shape)
    this.lanes = registers.lanes
    this.iv = registers.iv
    this.ivl = registers.ivl
    this.rowIvl = registers.rowIvl
    this.groupIvl = registers.groupIvl
    this.plumeIvl = registers.plumeIvl
    this.pre2 = new Float64Array(this.nk)
    this.pre3 = new Float64Array(this.nk)
    this.preG = new Float64Array(this.nk)
    this.reserve(FLUSH)
  }

  /** Raise the floor; it only ever goes up, so pruning only ever gets cheaper. */
  raise(value: number): void {
    if (value > this.floor) {
      this.floor = value
    }
  }

  /** Hand the register files on to the next solve of the same shape; this one is done. */
  release(): void {
    let spare = SPARE.get(this.shape)
    if (spare === undefined) {
      if (SPARE.size >= SPARE_SHAPES) {
        SPARE.clear()
      }
      spare = []
      SPARE.set(this.shape, spare)
    }
    spare.push({
      lanes: this.lanes,
      iv: this.iv,
      ivl: this.ivl,
      rowIvl: this.rowIvl,
      groupIvl: this.groupIvl,
      plumeIvl: this.plumeIvl,
    })
  }

  builds(): KernelBuild[] {
    return this.top.map((b) => ({ value: b.value, i: [...b.i] }))
  }

  /** Walk every item of one grid in order. */
  walkGrid(g: Grid): void {
    const goblets = g.cols[GOBLET]!.n
    for (const block of g.order) {
      this.walkItem(g, Math.floor(block / goblets), block % goblets)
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
    // the scalar bound's key slots, written in place
    const lo = this.iv.lo
    const hi = this.iv.hi

    for (let k = 0; k < nk; k++) {
      pre2[k] = base[k]! + sands.rows[a * nk + k]! + goblet.rows[b * nk + k]!
      lo[k] = pre2[k]! + g.free3.lo[k]!
      hi[k] = pre2[k]! + g.free3.hi[k]!
    }
    this.blocks++
    if (this.cut()) {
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
        if (this.cut()) {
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
        const keyLo = this.keyLo
        for (let k = 0; k < nk; k++) {
          const sum = pre2[k]! + circlet.rows[at + k]!
          if (keyLo[k]) {
            laneLo[k * LANES + j] = sum + g.free2.lo[k]!
          }
          laneHi[k * LANES + j] = sum + g.free2.hi[k]!
        }
      }
    }
  }

  /**
   * Bound the filled circlet lanes, then give every flower group of every
   * surviving piece a group lane. The survivors are read out of the lanes
   * first: filling group lanes can bound them, and that can flush, which bounds
   * the circlet lanes again.
   */
  private boundCirclet(): void {
    const g = this.grid
    const count = this.lane
    this.lane = 0
    if (!g || count === 0) {
      return
    }

    const p = this.p
    this.ivl.run(p, this.intervals)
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
    const groups = g.groups.length
    const groupLoT = g.groupLoT
    const groupHiT = g.groupHiT
    const pre3 = this.pre3
    const groupLo = this.groupIvl.lo
    const groupHi = this.groupIvl.hi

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

      // every flower group of the piece takes one group lane, filled key by
      // key from the transposed group ranges; `boundGroups` bounds them 128 at
      // a time and queues the rows of the groups that can win
      for (let i = 0; i < groups; ) {
        if (this.groupLane === LANES) {
          this.boundGroups()
        }
        const j0 = this.groupLane
        const run = Math.min(groups - i, LANES - j0)
        for (let y = 0; y < run; y++) {
          const at = (j0 + y) * 4
          this.groupItem[at] = a
          this.groupItem[at + 1] = b
          this.groupItem[at + 2] = c
          this.groupItem[at + 3] = i + y
        }
        for (let k = 0; k < nk; k++) {
          const pre = pre3[k]!
          const from = k * groups + i
          const to = k * LANES + j0
          if (this.keyLo[k]) {
            for (let y = 0; y < run; y++) {
              groupLo[to + y] = pre + groupLoT[from + y]!
            }
          }
          for (let y = 0; y < run; y++) {
            groupHi[to + y] = pre + groupHiT[from + y]!
          }
        }
        this.groupLane += run
        i += run
      }
    }
  }

  /**
   * Bound the filled group lanes and queue the rows of the groups that can win,
   * one row lane per flower piece, filled key by key from the transposed flower
   * column. A row's sums are summed the way the scalar stage summed them
   * (`pre3`, then the flower piece), so the bounds are the same ones.
   */
  private boundGroups(): void {
    const g = this.grid
    const n = this.groupLane
    this.groupLane = 0
    if (!g || n === 0) {
      return
    }
    const p = this.p
    this.groupIvl.run(p, this.intervals)
    this.groupPasses++
    const kept = this.keptG
    let keep = 0
    for (let j = 0; j < n; j++) {
      if (!hopelessLane(p, this.groupIvl, j, this.floor)) {
        kept[keep++] = j
      }
    }

    const nk = this.nk
    const base = this.base
    const sands = g.cols[SANDS]!.rows
    const goblet = g.cols[GOBLET]!.rows
    const circlet = g.cols[CIRCLET]!.rows
    const flowerLoT = g.flowerLoT
    const flowerHiT = g.flowerHiT
    const flowers = g.cols[FLOWER]!.n
    const plumes = g.cols[PLUME]!.n
    const pre = this.preG
    const rowLo = this.rowIvl.lo
    const rowHi = this.rowIvl.hi
    let last = -1
    for (let x = 0; x < keep; x++) {
      const at = kept[x]! * 4
      const a = this.groupItem[at]!
      const b = this.groupItem[at + 1]!
      const c = this.groupItem[at + 2]!
      const group = g.groups[this.groupItem[at + 3]!]!
      // a piece's groups sit in neighbouring lanes, so its sums are reused
      const piece = (a * 65536 + b) * 65536 + c
      if (piece !== last) {
        last = piece
        for (let k = 0; k < nk; k++) {
          pre[k] =
            base[k]! +
            sands[a * nk + k]! +
            goblet[b * nk + k]! +
            circlet[c * nk + k]!
        }
      }
      const end = group.first + group.len
      for (let d = group.first; d < end; ) {
        if (this.rowLane === LANES) {
          this.boundRows()
        }
        const j0 = this.rowLane
        const run = Math.min(end - d, LANES - j0)
        for (let y = 0; y < run; y++) {
          const to = (j0 + y) * 4
          this.rowItem[to] = a
          this.rowItem[to + 1] = b
          this.rowItem[to + 2] = c
          this.rowItem[to + 3] = d + y
        }
        for (let k = 0; k < nk; k++) {
          const sum0 = pre[k]!
          const from = k * flowers + d
          const to = k * LANES + j0
          if (this.keyLo[k]) {
            for (let y = 0; y < run; y++) {
              rowLo[to + y] = sum0 + flowerLoT[from + y]!
            }
          }
          for (let y = 0; y < run; y++) {
            rowHi[to + y] = sum0 + flowerHiT[from + y]!
          }
        }
        this.rowLane += run
        d += run
      }
      this.queued += group.len
      this.queuedPairs += group.len * plumes
      if (this.queued >= FLUSH) {
        this.flush()
      }
    }
  }

  /**
   * Whether no build in a block can win, the block's per-key ranges already
   * written to the key slots of `iv`.
   */
  private cut(): boolean {
    this.cuts++
    bound(this.p, this.iv)
    return hopeless(this.p, this.iv, this.floor)
  }

  /** Grow the survivor buffers to hold `rows` rows. */
  private reserve(rows: number): void {
    if (rows * 4 <= this.rowAt.length) {
      return
    }
    const pool = new Float64Array(rows * this.nk)
    pool.set(this.pool)
    this.pool = pool
    const rowAt = new Int32Array(rows * 4)
    rowAt.set(this.rowAt)
    this.rowAt = rowAt
  }

  /**
   * Bound the filled row lanes against the batched slot's range and keep the
   * rows that can win, their key sums summed again the way they were queued
   * (`pre3` then the flower piece), so their values match the queued ones.
   */
  private boundRows(): void {
    const g = this.grid
    const n = this.rowLane
    this.rowLane = 0
    if (!g || n === 0) {
      return
    }
    const p = this.p
    const floor = this.floor
    this.rowIvl.run(p, this.intervals)
    this.rowPasses++
    const nk = this.nk
    const base = this.base
    const sands = g.cols[SANDS]!.rows
    const goblet = g.cols[GOBLET]!.rows
    const circlet = g.cols[CIRCLET]!.rows
    const flower = g.cols[FLOWER]!.rows
    for (let j = 0; j < n; j++) {
      if (hopelessLane(p, this.rowIvl, j, floor)) {
        continue
      }
      const r = this.survivors++
      if (r * 4 + 4 > this.rowAt.length) {
        this.reserve(Math.max(FLUSH, r * 2))
      }
      const a = this.rowItem[j * 4]!
      const b = this.rowItem[j * 4 + 1]!
      const c = this.rowItem[j * 4 + 2]!
      const d = this.rowItem[j * 4 + 3]!
      this.rowAt[r * 4] = a
      this.rowAt[r * 4 + 1] = b
      this.rowAt[r * 4 + 2] = c
      this.rowAt[r * 4 + 3] = d
      for (let k = 0; k < nk; k++) {
        const pre =
          base[k]! +
          sands[a * nk + k]! +
          goblet[b * nk + k]! +
          circlet[c * nk + k]!
        this.pool[r * nk + k] = pre + flower[d * nk + k]!
      }
    }
  }

  /**
   * Bound what is pending (circlet lanes, then row lanes) and evaluate the
   * surviving rows with their plume pieces filling the lanes.
   */
  flush(): void {
    // the pending circlet lanes come first: the rows they queue join this flush
    this.boundCirclet()
    this.boundGroups()
    this.boundRows()
    const g = this.grid
    if (g && this.survivors > 0) {
      this.evaluate(g, this.survivors)
    }
    this.survivors = 0
    this.queued = 0
  }

  /**
   * Evaluate the surviving rows with their plume pieces. With more than one
   * plume group, each (row, plume group) pair is bounded first, and only the
   * groups that can still reach the floor are evaluated.
   */
  private evaluate(g: Grid, count: number): void {
    const groups = g.plumeGroups
    if (groups.length <= 1) {
      for (let row = 0; row < count; row++) {
        this.fillPlumes(g, row, 0, g.cols[PLUME]!.n)
      }
    } else {
      const nk = this.nk
      const n = groups.length
      const plumeLo = this.plumeIvl.lo
      const plumeHi = this.plumeIvl.hi
      const keyLo = this.keyLo
      for (let row = 0; row < count; row++) {
        const at = row * nk
        for (let q = 0; q < n; ) {
          if (this.plumeLane === LANES) {
            this.boundPlumes(g)
          }
          const j0 = this.plumeLane
          const run = Math.min(n - q, LANES - j0)
          for (let y = 0; y < run; y++) {
            this.plumeItem[(j0 + y) * 2] = row
            this.plumeItem[(j0 + y) * 2 + 1] = q + y
          }
          for (let k = 0; k < nk; k++) {
            const sum = this.pool[at + k]!
            const from = k * n + q
            const to = k * LANES + j0
            if (keyLo[k]) {
              for (let y = 0; y < run; y++) {
                plumeLo[to + y] = sum + g.plumeLoT[from + y]!
              }
            }
            for (let y = 0; y < run; y++) {
              plumeHi[to + y] = sum + g.plumeHiT[from + y]!
            }
          }
          this.plumeLane += run
          q += run
        }
      }
      this.boundPlumes(g)
    }
    if (this.evalLane > 0) {
      this.score(g, this.evalRow, this.evalLast, this.evalLane)
      this.evalLane = 0
    }
  }

  /** Bound the filled plume lanes and evaluate the plume groups that can win. */
  private boundPlumes(g: Grid): void {
    const n = this.plumeLane
    this.plumeLane = 0
    if (n === 0) {
      return
    }
    const p = this.p
    const floor = this.floor
    this.plumeIvl.run(p, this.intervals)
    this.plumePasses++
    for (let j = 0; j < n; j++) {
      if (hopelessLane(p, this.plumeIvl, j, floor)) {
        continue
      }
      const group = g.plumeGroups[this.plumeItem[j * 2 + 1]!]!
      this.fillPlumes(g, this.plumeItem[j * 2]!, group.first, group.len)
    }
  }

  /** Fill evaluator lanes with row `row` and plume pieces `[first, first + len)`, scoring every full batch. */
  private fillPlumes(g: Grid, row: number, first: number, len: number): void {
    const nk = this.nk
    const nLast = g.cols[PLUME]!.n
    const batch = g.batch
    const data = this.lanes.data
    const at = row * nk
    const end = first + len
    let i = first
    while (i < end) {
      const lane = this.evalLane
      const run = Math.min(end - i, LANES - lane)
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
        this.evalRow[lane + x] = row
        this.evalLast[lane + x] = i + x
      }
      this.evalLane += run
      i += run
      if (this.evalLane === LANES) {
        this.score(g, this.evalRow, this.evalLast, LANES)
        this.evalLane = 0
      }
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
