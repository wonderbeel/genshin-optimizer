/**
 * The search: walk every block of builds in a fixed slot order (`SLOT_ORDER`),
 * skip the blocks whose interval bound cannot reach the top-N floor or meet the
 * constraints, and evaluate the rest `LANES` builds at a time.
 *
 * For each (sands, goblet) block the search bounds circlet runs, then circlet
 * pieces, then flower groups, then (circlet, flower) rows against the plume
 * range, then each surviving row against plume groups. Every stage after the
 * first fills lanes and bounds `LANES` candidates per pass of `Ivl`.
 *
 * Stat sums follow the slot order (base, then `SLOT_ORDER`), not `precompute`'s
 * (base, then `allArtifactSlotKeys`), so a value here can differ from
 * `precompute`'s in the last bits. Callers that report values re-score the
 * kept builds with `precompute`.
 */
import type { Interval } from './bounds.js'
import { bound, hopeless, makeInterval } from './bounds.js'
import type { IntervalPass } from './codegen.js'
import { evalOne, Lanes, makeScalarValues } from './evaluate.js'
import type { Grid, PieceRows } from './grid.js'
import { CIRCLET, FLOWER, GOBLET, PLUME, SANDS } from './grid.js'
import { hopelessLane, Ivl } from './ivl.js'
import { LANES, upper } from './ops.js'
import type { Program } from './program.js'

/** Rows queued before a flush; a multiple of `LANES` keeps the bound passes full. */
const FLUSH = 16 * LANES

/** `i[s]` indexes `arts.values[allArtifactSlotKeys[s]]` */
export type KernelBuild = { value: number; i: number[] }

/** Comparator for builds with equal objective values (negative means `a` ranks before `b`). */
export type TieBreak = (a: readonly number[], b: readonly number[]) => number

/** What a solve needs from `prepare.ts`, shared by every solve of a worker. */
export type SolveSetup = {
  p: Program
  /** base stats per read key, the sum every build starts from */
  base: Float64Array
  /** per-slot stat rows in canonical slot order, for exact candidate verification */
  table: PieceRows
  /** the interval pass generated for the solve's facts */
  intervals: IntervalPass
  /**
   * Per key, how `intervals` uses its low end:
   * 0 = dead (skip writing `lo`), 1 = live, 2 = live and clamp `>= 0`
   * (non-negative float key widened by `keySlack`).
   */
  keyLo: Uint8Array
  /** per key, whether the sum is provably non-negative (clamp `iv.lo >= 0` in scalar bounds) */
  keyNonneg: Uint8Array
  /** register files of finished solves, taken by the next one */
  spare: Registers[]
}

export type KernelResult = {
  /** best first */
  builds: KernelBuild[]
  /** builds in the grids */
  buildsCount: number
  /** builds the bounds let through to the evaluator */
  evaluated: number
}

export function resultOf(buildsCount: number, solve: Solve): KernelResult {
  return { builds: solve.builds(), buildsCount, evaluated: solve.evaluated }
}

/** A solve's register files: everything sized by its program alone. */
export type Registers = {
  lanes: Lanes
  scalarVal: Float64Array
  iv: Interval
  ivl: Ivl
  rowIvl: Ivl
  groupIvl: Ivl
  plumeIvl: Ivl
}

/**
 * One solve's state: its register files, bound scratch, the candidates waiting
 * to be bounded and evaluated, and the top N kept so far. `walkItem` walks one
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

  // per-block scratch, reused: walkItem is never reentrant
  private readonly pre2: Float64Array
  private readonly pre3: Float64Array

  /**
   * The grid the pending lanes and survivors belong to. Walking a block of
   * another grid flushes them first.
   */
  private grid: Grid | undefined
  /** circlet lanes filled and not yet bounded, and their (sands, goblet, piece) */
  private lane = 0
  private readonly laneItem = new Int32Array(LANES * 3)
  private readonly keptC = new Int32Array(LANES)
  /**
   * Queued (circlet, flower) rows, one lane each, with the plume slot's range
   * already added, bounded `LANES` at a time. `rowItem` holds each lane's
   * (sands, goblet, circlet, flower) grid-local indices.
   */
  readonly rowIvl: Ivl
  /**
   * Flower groups of surviving circlet pieces, one lane each, bounded `LANES` at
   * a time before their rows are queued. `groupItem` holds each lane's
   * (sands, goblet, circlet, group).
   */
  readonly groupIvl: Ivl
  /**
   * (surviving row, plume group) pairs, one lane each, bounded `LANES` at a time
   * so only plume groups that can win are evaluated. `plumeItem` holds each
   * lane's (row, group).
   */
  readonly plumeIvl: Ivl
  private plumeLane = 0
  private readonly plumeItem = new Int32Array(LANES * 2)
  /** the evaluator's lanes filled and not yet scored, and each lane's (row, plume) */
  private evalLane = 0
  private readonly evalRow = new Int32Array(LANES)
  private readonly evalLast = new Int32Array(LANES)
  private groupLane = 0
  private readonly groupItem = new Int32Array(LANES * 4)
  private readonly keptG = new Int32Array(LANES)
  /** the group stage's own sums, since it can run while the circlet stage holds `pre3` */
  private readonly preG: Float64Array
  private rowLane = 0
  private readonly rowItem = new Int32Array(LANES * 4)
  /** rows queued since the last evaluation, which runs every `FLUSH` of them */
  private queued = 0
  /**
   * Rows that survived their bound, waiting to be evaluated: key sums at
   * `pool[r * nk]`, indices at `rowAt[r * 4]`. Few rows survive, so their sums
   * are computed again here instead of stored for every queued row.
   */
  private pool = new Float64Array(0)
  private rowAt = new Int32Array(0)
  private survivors = 0

  private readonly intervals: IntervalPass
  private readonly table: PieceRows
  private readonly keyLo: Uint8Array
  private readonly keyNonneg: Uint8Array
  private readonly scalarVal: Float64Array
  private readonly tieBreak: TieBreak
  private readonly spare: Registers[]

  constructor(setup: SolveSetup, topN: number, tieBreak: TieBreak = compare) {
    const p = setup.p
    this.p = p
    this.base = setup.base
    this.table = setup.table
    this.intervals = setup.intervals
    this.keyLo = setup.keyLo
    this.keyNonneg = setup.keyNonneg
    this.tieBreak = tieBreak
    this.spare = setup.spare
    this.nk = p.keys.length
    this.topN = topN
    // reusing register files matters for small filters, which would otherwise
    // spend most of their time allocating them
    const registers = this.spare.pop() ?? {
      lanes: new Lanes(p),
      scalarVal: makeScalarValues(p),
      iv: makeInterval(p),
      ivl: new Ivl(p),
      rowIvl: new Ivl(p),
      groupIvl: new Ivl(p),
      plumeIvl: new Ivl(p),
    }
    this.lanes = registers.lanes
    this.scalarVal = registers.scalarVal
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

  /** Raise the floor; it never goes down. */
  raise(value: number): void {
    if (value > this.floor) {
      this.floor = value
    }
  }

  /** Hand the register files to the next solve. This solve must not be used afterwards. */
  release(): void {
    this.spare.push({
      lanes: this.lanes,
      scalarVal: this.scalarVal,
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

    const keyNonneg = this.keyNonneg
    for (let k = 0; k < nk; k++) {
      pre2[k] = base[k]! + sands.rows[a * nk + k]! + goblet.rows[b * nk + k]!
      const l = pre2[k]! + g.free3.lo[k]!
      lo[k] = keyNonneg[k] && l < 0 ? 0 : l
      hi[k] = pre2[k]! + g.free3.hi[k]!
    }
    if (this.cut()) {
      return
    }

    // with the circlet fixed, flower and plume stay free. Each circlet piece
    // takes one lane, and lanes carry over to the next block, so one pass can
    // bound the pieces of several blocks
    const laneLo = this.ivl.lo
    const laneHi = this.ivl.hi
    for (const run of g.circletGroups) {
      if (run.len > 1) {
        for (let k = 0; k < nk; k++) {
          const l = pre2[k]! + run.lo[k]! + g.free2.lo[k]!
          lo[k] = keyNonneg[k] && l < 0 ? 0 : l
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
          const loMode = keyLo[k]!
          if (loMode) {
            const l = sum + g.free2.lo[k]!
            laneLo[k * LANES + j] = loMode === 2 && l < 0 ? 0 : l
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
    this.ivl.run(this.intervals)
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

      // each flower group of the piece takes one group lane, filled key by key
      // from the transposed group ranges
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
          const loMode = this.keyLo[k]!
          if (loMode === 1) {
            for (let y = 0; y < run; y++) {
              groupLo[to + y] = pre + groupLoT[from + y]!
            }
          } else if (loMode === 2) {
            for (let y = 0; y < run; y++) {
              const l = pre + groupLoT[from + y]!
              groupLo[to + y] = l < 0 ? 0 : l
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
   * column.
   */
  private boundGroups(): void {
    const g = this.grid
    const n = this.groupLane
    this.groupLane = 0
    if (!g || n === 0) {
      return
    }
    const p = this.p
    this.groupIvl.run(this.intervals)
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
    const pre = this.preG
    const rowLo = this.rowIvl.lo
    const rowHi = this.rowIvl.hi
    let lastA = -1
    let lastB = -1
    let lastC = -1
    for (let x = 0; x < keep; x++) {
      const at = kept[x]! * 4
      const a = this.groupItem[at]!
      const b = this.groupItem[at + 1]!
      const c = this.groupItem[at + 2]!
      const group = g.groups[this.groupItem[at + 3]!]!
      // a piece's groups sit in neighbouring lanes, so its sums are reused
      if (a !== lastA || b !== lastB || c !== lastC) {
        lastA = a
        lastB = b
        lastC = c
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
          const loMode = this.keyLo[k]!
          if (loMode === 1) {
            for (let y = 0; y < run; y++) {
              rowLo[to + y] = sum0 + flowerLoT[from + y]!
            }
          } else if (loMode === 2) {
            for (let y = 0; y < run; y++) {
              const l = sum0 + flowerLoT[from + y]!
              rowLo[to + y] = l < 0 ? 0 : l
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
      if (this.queued >= FLUSH) {
        this.flushRows()
      }
    }
  }

  /**
   * Whether no build in a block can win, the block's per-key ranges already
   * written to the key slots of `iv`.
   */
  private cut(): boolean {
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
   * Bound the filled row lanes against the plume slot's range and keep the rows
   * that can win. Their key sums are recomputed in the order they were queued
   * (`pre3`, then the flower piece), so they match the bounded values.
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
    this.rowIvl.run(this.intervals)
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
   * Bound what is pending (circlet lanes, then group lanes, then row lanes) and
   * evaluate the surviving rows with their plume pieces filling the lanes.
   */
  flush(): void {
    // the pending circlet lanes come first: the rows they queue join this flush
    this.boundCirclet()
    this.boundGroups()
    this.flushRows()
  }

  /** Bound pending row lanes and evaluate all surviving rows without re-entering circlet/group stages. */
  private flushRows(): void {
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
            const loMode = keyLo[k]!
            if (loMode === 1) {
              for (let y = 0; y < run; y++) {
                plumeLo[to + y] = sum + g.plumeLoT[from + y]!
              }
            } else if (loMode === 2) {
              for (let y = 0; y < run; y++) {
                const l = sum + g.plumeLoT[from + y]!
                plumeLo[to + y] = l < 0 ? 0 : l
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
    this.plumeIvl.run(this.intervals)
    for (let j = 0; j < n; j++) {
      if (hopelessLane(p, this.plumeIvl, j, this.floor)) {
        continue
      }
      const group = g.plumeGroups[this.plumeItem[j * 2 + 1]!]!
      this.fillPlumes(g, this.plumeItem[j * 2]!, group.first, group.len)
    }
  }

  /** Fill evaluator lanes with row `row` and plume pieces `[first, first + len)`, scoring each full batch. */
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
    let weakest = this.weakest()
    for (let j = 0; j < lane; j++) {
      const value = data[objective + j]!
      // Pad the fast filter so a 1-ULP difference between SLOT_ORDER and
      // canonical slot order never drops a winning build; `offer` verifies
      // exact values and constraints in canonical slot order.
      if (!(upper(value) >= weakest)) {
        continue
      }
      let ok = true
      for (const c of p.constraints) {
        if (!(upper(data[c.slot * LANES + j]!) >= c.min)) {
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
      this.offer(i)
      weakest = this.weakest()
    }
  }

  /** The value a build must reach to enter the top N; -Infinity while it is not full. */
  private weakest(): number {
    if (this.topN <= 0) {
      return Number.POSITIVE_INFINITY
    }
    return this.top.length === this.topN
      ? this.top[this.top.length - 1]!.value
      : Number.NEGATIVE_INFINITY
  }

  /** Verify a candidate in canonical slot order and rank it against the top N. */
  private offer(i: number[]): void {
    const v = this.scalarVal
    const nk = this.nk
    const rows = this.table.rows
    for (let k = 0; k < nk; k++) {
      let sum = this.base[k]!
      for (let s = 0; s < rows.length; s++) {
        sum += rows[s]![i[s]! * nk + k]!
      }
      v[k] = sum
    }
    evalOne(this.p, v)
    for (const c of this.p.constraints) {
      if (!(v[c.slot]! >= c.min)) {
        return
      }
    }
    const value = v[this.p.objective]!
    if (!(value >= this.weakest())) {
      return
    }
    const top = this.top
    // best first; ties by `tieBreak` so which tied build is kept does not
    // depend on walk order
    let at = top.length
    while (at > 0) {
      const other = top[at - 1]!
      if (
        other.value > value ||
        (other.value === value && this.tieBreak(i, other.i) > 0)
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
