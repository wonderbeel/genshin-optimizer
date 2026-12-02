/**
 * A grid of candidates prepared for the search: per artifact slot, the grid's
 * pieces and their stat rows, the per-key ranges the bounds need, and the last
 * slot transposed so a run of its pieces fills the lanes contiguously.
 *
 * A grid is one filter (for example one set permutation from `artSetPerm`).
 * All grids of a solve share one floor.
 */

import { allArtifactSlotKeys } from '@genshin-optimizer/gi/consts'
import type { ArtifactsBySlot } from '../common.js'

import type { Program } from './program.js'

/**
 * The order the search fixes artifact slots in, as indices into
 * `allArtifactSlotKeys`. Sands, goblet and circlet have varying main stats, so
 * fixing them first tightens every bound below them. Flower and plume come last.
 */
export const SLOT_ORDER: readonly number[] = [2, 3, 4, 0, 1]

/** Each slot's index into `allArtifactSlotKeys` (and into `Grid.cols`), named. */
export const [SANDS, GOBLET, CIRCLET, FLOWER, PLUME] = SLOT_ORDER as [
  number,
  number,
  number,
  number,
  number,
]

/** The slots left free below a (sands, goblet) block, in walk order. */
const FREE = [CIRCLET, FLOWER, PLUME]

/** One artifact slot restricted to a grid's candidates. */
type Column = {
  n: number
  /** `rows[i * keys + k]`, grid-local row `i` */
  rows: Float64Array
  /** grid row -> index in `arts.values[slot]` */
  back: Int32Array
}

/** A per-key range over a set of slots. */
type KeyRange = { lo: Float64Array; hi: Float64Array }

/**
 * Flower pieces bounded together before their rows are queued. Smaller groups
 * cost more bounds, larger ones queue more rows; 8 measured fastest.
 */
const GROUP = 8

/** Circlet pieces bounded together before each piece is bounded on its own. */
const CIRCLET_GROUP = 16

/**
 * Plume pieces bounded together against a surviving row before any of them is
 * evaluated, so a row only evaluates the plume groups that can still win.
 */
const PLUME_GROUP = 16

/** A run of neighbouring pieces of one slot and the range of its key sums. */
type Group = {
  first: number
  len: number
  lo: Float64Array
  hi: Float64Array
}

export type Grid = {
  cols: Column[]
  /** the last slot of `SLOT_ORDER`, key-major: `[k * n + i]` */
  batch: Float64Array
  /**
   * The flower slot, key-major like `batch`, with `free1` (the plume slot's
   * range) already added to each end: a row lane's ends are its `pre3` plus these
   */
  flowerLoT: Float64Array
  flowerHiT: Float64Array
  /** per key, the range of the sum over the free slots of each bound stage */
  free3: KeyRange
  free2: KeyRange
  free1: KeyRange
  /** the flower slot in runs of `GROUP`, so a hopeless run costs one bound */
  groups: Group[]
  /**
   * The flower groups' ranges key-major, `[k * groups.length + i]`, with `free1`
   * added like the flower ends: a group lane's ends are its `pre3` plus these
   */
  groupLoT: Float64Array
  groupHiT: Float64Array
  /** the circlet slot in runs of `CIRCLET_GROUP`, before its per-piece bounds */
  circletGroups: Group[]
  /** the plume slot in runs of `PLUME_GROUP`, bounded against each surviving row */
  plumeGroups: Group[]
  /** the plume groups' ranges key-major, `[k * plumeGroups.length + i]` */
  plumeLoT: Float64Array
  plumeHiT: Float64Array
  builds: number
  /**
   * The grid's (sands, goblet) blocks in walk order, as `sands * goblets + goblet`.
   * Identity here; `blockOrder` in `prepare.ts` sorts it best first.
   */
  order: Int32Array
}

/**
 * `col`'s pieces in runs of `run`: a run's range holds every one of its pieces,
 * so bounding the run once can skip all the per-piece bounds below it.
 */
function runsOf(col: Column, nk: number, run: number, arena: Arena): Group[] {
  const groups: Group[] = []
  for (let first = 0; first < col.n; first += run) {
    const len = Math.min(run, col.n - first)
    const lo = arena.floats(nk).fill(Number.POSITIVE_INFINITY)
    const hi = arena.floats(nk).fill(Number.NEGATIVE_INFINITY)
    for (let i = first; i < first + len; i++) {
      for (let k = 0; k < nk; k++) {
        const x = col.rows[i * nk + k]!
        if (Number.isNaN(x)) {
          lo[k] = Number.NaN
          hi[k] = Number.NaN
        } else {
          if (x < lo[k]!) {
            lo[k] = x
          }
          if (x > hi[k]!) {
            hi[k] = x
          }
        }
      }
    }
    groups.push({ first, len, lo, hi })
  }
  return groups
}

/**
 * Typed arrays carved out of one buffer that is reused from grid to grid. A set
 * exclusion can split a solve into hundreds of thousands of small grids, and
 * allocating a few dozen arrays per grid costs more than walking it. Arrays
 * taken before `reset` must not be read after it.
 */
export class Arena {
  private f = new Float64Array(1 << 12)
  private fAt = 0
  private i = new Int32Array(1 << 10)
  private iAt = 0

  /** `n` zeroed floats */
  floats(n: number): Float64Array {
    if (this.fAt + n > this.f.length) {
      // views taken before keep the old buffer alive
      this.f = new Float64Array(Math.max(2 * this.f.length, n))
      this.fAt = 0
    }
    const out = this.f.subarray(this.fAt, this.fAt + n).fill(0)
    this.fAt += n
    return out
  }

  /** `n` zeroed integers */
  ints(n: number): Int32Array {
    if (this.iAt + n > this.i.length) {
      this.i = new Int32Array(Math.max(2 * this.i.length, n))
      this.iAt = 0
    }
    const out = this.i.subarray(this.iAt, this.iAt + n).fill(0)
    this.iAt += n
    return out
  }

  reset(): void {
    this.fAt = 0
    this.iAt = 0
  }
}

/**
 * Every piece of `arts` as a row of the program's keys, per slot, plus the
 * piece rankings the walk order uses. Read once per solve; every grid gathers
 * its columns from it.
 */
export type PieceRows = {
  /** per slot, `rows[s][i * keys + k]` for piece `i` of `arts.values[slot]` */
  rows: Float64Array[]
  /** per slot, its pieces ranked for the walk (`walkOrder`) */
  ranks: SlotRanks[] | undefined
}

/**
 * A slot's pieces ranked by score (weighted sum, best first, ties by index) and
 * by place along the slot's main direction (ties by score rank), each with its
 * inverse. A grid orders its share of the pieces with integer sorts on these
 * ranks instead of sorting scores itself.
 */
type SlotRanks = {
  score: Int32Array
  byScore: Int32Array
  direction: Int32Array
  byDirection: Int32Array
}

export function pieceRows(
  p: Program,
  arts: ArtifactsBySlot,
  flowerWeights?: Float64Array
): PieceRows {
  const nk = p.keys.length
  const rows = allArtifactSlotKeys.map((slotKey) => {
    const pieces = arts.values[slotKey]
    const out = new Float64Array(pieces.length * nk)
    pieces.forEach((piece, i) => {
      for (let k = 0; k < nk; k++) {
        out[i * nk + k] = piece.values[p.keys[k]!] ?? 0
      }
    })
    return out
  })
  if (flowerWeights === undefined || nk === 0) {
    return { rows, ranks: undefined }
  }
  const ranks = rows.map((slot): SlotRanks => {
    const score = new Float64Array(slot.length / Math.max(nk, 1))
    for (let i = 0; i < score.length; i++) {
      let sum = 0
      for (let k = 0; k < nk; k++) {
        sum += flowerWeights[k]! * slot[i * nk + k]!
      }
      score[i] = sum
    }
    const byScore = ranked(
      score.length,
      (a, b) => score[b]! - score[a]! || a - b
    )
    const along = alongDirection(slot, nk, flowerWeights)
    const scoreRank = inverse(byScore)
    const byDirection = ranked(
      score.length,
      (a, b) => along[b]! - along[a]! || scoreRank[a]! - scoreRank[b]!
    )
    return {
      score: scoreRank,
      byScore,
      direction: inverse(byDirection),
      byDirection,
    }
  })
  return { rows, ranks }
}

/** The pieces `0..n-1` in the order `before` sorts them. */
function ranked(
  n: number,
  before: (a: number, b: number) => number
): Int32Array {
  return Int32Array.from({ length: n }, (_, i) => i).sort(before)
}

/** The rank of each piece in `order`. */
function inverse(order: Int32Array): Int32Array {
  const out = new Int32Array(order.length)
  for (let r = 0; r < order.length; r++) {
    out[order[r]!] = r
  }
  return out
}

/**
 * Each piece's place along the direction in which its slot's weighted stats
 * (`rows` scaled by `weights`) vary most: the top principal direction, by
 * power iteration on their covariance.
 */
function alongDirection(
  rows: Float64Array,
  nk: number,
  weights: Float64Array
): Float64Array {
  const n = nk === 0 ? 0 : rows.length / nk
  const along = new Float64Array(n)
  if (n < 2) {
    return along
  }
  const vs = new Float64Array(n * nk)
  const mean = new Float64Array(nk)
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < nk; k++) {
      vs[i * nk + k] = weights[k]! * rows[i * nk + k]!
      mean[k] += vs[i * nk + k]! / n
    }
  }
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < nk; k++) {
      vs[i * nk + k] -= mean[k]!
    }
  }
  let u = new Float64Array(nk).fill(1 / Math.sqrt(nk))
  for (let it = 0; it < 30; it++) {
    const next = new Float64Array(nk)
    for (let i = 0; i < n; i++) {
      let dot = 0
      for (let k = 0; k < nk; k++) {
        dot += vs[i * nk + k]! * u[k]!
      }
      for (let k = 0; k < nk; k++) {
        next[k] += dot * vs[i * nk + k]!
      }
    }
    let norm = 0
    for (let k = 0; k < nk; k++) {
      norm += next[k]! * next[k]!
    }
    if (!(norm > 0)) {
      break
    }
    norm = Math.sqrt(norm)
    for (let k = 0; k < nk; k++) {
      next[k] /= norm
    }
    u = next
  }
  for (let i = 0; i < n; i++) {
    let dot = 0
    for (let k = 0; k < nk; k++) {
      dot += vs[i * nk + k]! * u[k]!
    }
    along[i] = dot
  }
  return along
}

/**
 * Runs of a slot's walk order re-sorted together along its main direction: wide
 * enough to gather pieces of a similar make-up into one run, narrow enough to
 * keep the walk close to best first. 4 measured faster than 2 or 8.
 */
const BAND_RUNS = 4

/**
 * `pieces` in walk order: best first by score, then each band of
 * `run * BAND_RUNS` pieces re-sorted along the slot's main direction. Pieces
 * with a similar score can differ in make-up (crit rate against crit damage),
 * and a run's range takes each stat's maximum separately. Neighbours along the
 * main direction share a make-up, so a run's range sits closer to its best
 * piece. A slot that fits in one run keeps the score order, since a single
 * run's range does not depend on order.
 */
function walkOrder(
  pieces: readonly number[],
  r: SlotRanks,
  run: number,
  arena: Arena
): Int32Array {
  const n = pieces.length
  const out = arena.ints(n)
  for (let i = 0; i < n; i++) {
    out[i] = r.score[pieces[i]!]!
  }
  out.sort()
  if (n <= run) {
    for (let i = 0; i < n; i++) {
      out[i] = r.byScore[out[i]!]!
    }
    return out
  }
  const band = run * BAND_RUNS
  for (let first = 0; first < n; first += band) {
    const part = out.subarray(first, Math.min(n, first + band))
    for (let i = 0; i < part.length; i++) {
      part[i] = r.direction[r.byScore[part[i]!]!]!
    }
    part.sort()
    for (let i = 0; i < part.length; i++) {
      part[i] = r.byDirection[part[i]!]!
    }
  }
  return out
}

/** Restrict the rows to `grid`'s candidates and measure what the bounds need; arrays come from `arena`. */
export function gatherGrid(
  p: Program,
  table: PieceRows,
  grid: readonly (readonly number[])[],
  arena: Arena = new Arena(),
  keySlack?: Float64Array
): Grid {
  const nk = p.keys.length
  const cols = allArtifactSlotKeys.map((_, s): Column => {
    const all = table.rows[s]!
    // the free slots are walked in runs. A run of similar pieces has a tight
    // range, so its bound cuts more, and best-first order raises the floor early
    const run = s === FLOWER ? GROUP : s === PLUME ? PLUME_GROUP : CIRCLET_GROUP
    const ranks = table.ranks?.[s]
    const idx =
      s !== SANDS && s !== GOBLET && ranks !== undefined
        ? walkOrder(grid[s]!, ranks, run, arena)
        : grid[s]!
    const rows = arena.floats(idx.length * nk)
    const back = arena.ints(idx.length)
    for (let i = 0; i < idx.length; i++) {
      const from = idx[i]! * nk
      back[i] = idx[i]!
      for (let k = 0; k < nk; k++) {
        rows[i * nk + k] = all[from + k]!
      }
    }
    return { n: idx.length, rows, back }
  })

  /** `col` key-major: one key's run of candidates is contiguous */
  const transposed = (col: Column): Float64Array => {
    const out = arena.floats(nk * col.n)
    for (let i = 0; i < col.n; i++) {
      for (let k = 0; k < nk; k++) {
        out[k * col.n + i] = col.rows[i * nk + k]!
      }
    }
    return out
  }
  const batch = transposed(cols[PLUME]!)

  /** per key, the min and max of one slot's pieces */
  const slotRange = (col: Column): KeyRange => {
    const lo = arena.floats(nk).fill(Number.POSITIVE_INFINITY)
    const hi = arena.floats(nk).fill(Number.NEGATIVE_INFINITY)
    for (let i = 0; i < col.n; i++) {
      for (let k = 0; k < nk; k++) {
        const x = col.rows[i * nk + k]!
        if (Number.isNaN(x)) {
          lo[k] = Number.NaN
          hi[k] = Number.NaN
        } else {
          if (x < lo[k]!) {
            lo[k] = x
          }
          if (x > hi[k]!) {
            hi[k] = x
          }
        }
      }
    }
    return { lo, hi }
  }
  const ranges = FREE.map((s) => slotRange(cols[s]!))
  /**
   * The range of the sum over the last `count` slots of `FREE`: the sum of the
   * per-slot ranges, since each slot contributes its own min and max.
   */
  const range = (count: number): KeyRange => {
    const lo = arena.floats(nk)
    const hi = arena.floats(nk)
    for (let r = ranges.length - count; r < ranges.length; r++) {
      // an empty slot makes the grid empty, so its range cannot matter
      if (cols[FREE[r]!]!.n === 0) {
        continue
      }
      for (let k = 0; k < nk; k++) {
        lo[k] += ranges[r]!.lo[k]!
        hi[k] += ranges[r]!.hi[k]!
      }
    }
    if (keySlack) {
      // widen non-integer keys outward so different f64 sum orders cannot
      // flip a discontinuous threshold (`step` / `select`) past its boundary
      for (let k = 0; k < nk; k++) {
        lo[k] -= keySlack[k]!
        hi[k] += keySlack[k]!
      }
    }
    return { lo, hi }
  }

  const free1 = range(1)
  // the plume range is added here once, not per lane fill. The sums can round
  // differently in the last bit, which the padded bound comparison
  // (`hopelessLane`) absorbs
  const flowers = cols[FLOWER]!.n
  const flowerLoT = transposed(cols[FLOWER]!)
  const flowerHiT = arena.floats(nk * flowers)
  for (let k = 0; k < nk; k++) {
    for (let i = 0; i < flowers; i++) {
      const at = k * flowers + i
      flowerHiT[at] = flowerLoT[at]! + free1.hi[k]!
      flowerLoT[at] = flowerLoT[at]! + free1.lo[k]!
    }
  }
  const groups = runsOf(cols[FLOWER]!, nk, GROUP, arena)
  const groupLoT = arena.floats(nk * groups.length)
  const groupHiT = arena.floats(nk * groups.length)
  groups.forEach((group, i) => {
    for (let k = 0; k < nk; k++) {
      groupLoT[k * groups.length + i] = group.lo[k]! + free1.lo[k]!
      groupHiT[k * groups.length + i] = group.hi[k]! + free1.hi[k]!
    }
  })
  const circletGroups = runsOf(cols[CIRCLET]!, nk, CIRCLET_GROUP, arena)
  const plumeGroups = runsOf(cols[PLUME]!, nk, PLUME_GROUP, arena)
  const plumeLoT = arena.floats(nk * plumeGroups.length)
  const plumeHiT = arena.floats(nk * plumeGroups.length)
  plumeGroups.forEach((group, i) => {
    for (let k = 0; k < nk; k++) {
      const slack = keySlack ? keySlack[k]! : 0
      plumeLoT[k * plumeGroups.length + i] = group.lo[k]! - slack
      plumeHiT[k * plumeGroups.length + i] = group.hi[k]! + slack
    }
  })

  const builds = cols.reduce((n, c) => n * c.n, 1)
  return {
    cols,
    batch,
    flowerLoT,
    flowerHiT,
    free3: range(3),
    free2: range(2),
    free1,
    groups,
    groupLoT,
    groupHiT,
    circletGroups,
    plumeGroups,
    plumeLoT,
    plumeHiT,
    builds,
    order: identity(arena.ints(cols[SANDS]!.n * cols[GOBLET]!.n)),
  }
}

function identity(order: Int32Array): Int32Array {
  for (let i = 0; i < order.length; i++) {
    order[i] = i
  }
  return order
}
