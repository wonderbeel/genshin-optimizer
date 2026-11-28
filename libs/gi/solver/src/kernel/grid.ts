/**
 * A grid of candidates, prepared for the search: per artifact slot the grid's
 * pieces and their stat rows, the per-key ranges the bounds need, and the batched
 * slot transposed so a run of its candidates fills the lanes contiguously.
 *
 * A grid is one set permutation (`artSetPerm`) or the whole space; the kernel
 * solves every grid of a job with the same floor.
 */

import { allArtifactSlotKeys } from '@genshin-optimizer/gi/consts'
import type { ArtifactsBySlot } from '../common.js'

import type { Program } from './program.js'

/**
 * Artifact slots fixed in this order; indices into `allArtifactSlotKeys`.
 * Sands, goblet and circlet carry varying main stats, so fixing them first
 * tightens every bound below; flower and plume are left to the batched last slot.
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
export type Column = {
  n: number
  /** `rows[i * keys + k]`, grid-local row `i` */
  rows: Float64Array
  /** grid row -> index in `arts.values[slot]` */
  back: Int32Array
}

/** A per-key range over a set of slots. */
export type KeyRange = { lo: Float64Array; hi: Float64Array }

/**
 * Flower pieces bounded together before their rows are queued. Smaller runs
 * cost more scalar bounds, larger ones queue more rows: 8 beat 16 by 15-25% on
 * every job tried (site Ineffa, bench Furina, Zibai, Ineffa); 4 and 32 lose.
 */
export const GROUP = 8

/** Circlet pieces bounded together before their own bounds are paid. */
export const CIRCLET_GROUP = 16

/** A run of neighbouring pieces of one slot and the range of its key sums. */
export type Group = {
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
   * The flower slot, key-major like `batch`, with `free1` (the batched slot's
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
  builds: number
  /** work items (sands × goblet) in this grid, and its index in the job's numbering */
  items: number
  first: number
  /**
   * The grid's (sands, goblet) blocks in the order they are walked, as
   * `sands * goblets + goblet`: best first (`prepareKernel`), identity until then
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
        if (x < lo[k]!) {
          lo[k] = x
        }
        if (x > hi[k]!) {
          hi[k] = x
        }
      }
    }
    groups.push({ first, len, lo, hi })
  }
  return groups
}

/**
 * Typed arrays carved out of one buffer that is reused from grid to grid. A
 * set exclusion can split a solve into hundreds of thousands of grids of a few
 * thousand builds, and allocating their few dozen small arrays each took longer
 * than walking them. Whatever was taken before `reset` must no longer be read.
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
 * Every piece of `arts` as a row of the program's keys, per slot, and each
 * flower's score: what every grid of a solve gathers its columns from, read
 * once instead of per grid (a set exclusion can make hundreds of thousands).
 */
export type PieceRows = {
  /** per slot, `rows[s][i * keys + k]` for piece `i` of `arts.values[slot]` */
  rows: Float64Array[]
  /** per flower piece, its weighted sum, to walk the flower slot best first */
  flowerScore: Float64Array | undefined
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
  let flowerScore: Float64Array | undefined
  if (flowerWeights !== undefined) {
    const flowers = rows[FLOWER]!
    flowerScore = new Float64Array(
      arts.values[allArtifactSlotKeys[FLOWER]!].length
    )
    for (let i = 0; i < flowerScore.length; i++) {
      let score = 0
      for (let k = 0; k < nk; k++) {
        score += flowerWeights[k]! * flowers[i * nk + k]!
      }
      flowerScore[i] = score
    }
  }
  return { rows, flowerScore }
}

/** Restrict `arts` to `grid`'s candidates and measure what the bounds need. */
export function prepareGrid(
  p: Program,
  arts: ArtifactsBySlot,
  grid: readonly (readonly number[])[],
  flowerWeights?: Float64Array
): Grid {
  return gatherGrid(p, pieceRows(p, arts, flowerWeights), grid)
}

/** `prepareGrid` from rows read beforehand, its arrays taken from `arena`. */
export function gatherGrid(
  p: Program,
  table: PieceRows,
  grid: readonly (readonly number[])[],
  arena: Arena = new Arena()
): Grid {
  const nk = p.keys.length
  const cols = allArtifactSlotKeys.map((_, s): Column => {
    const all = table.rows[s]!
    const score = table.flowerScore
    // the flower slot is walked in runs of `GROUP`, and a run of similar pieces
    // has a tight range: its bound cuts more runs, and the best pieces come
    // first, which raises the floor early
    const idx =
      s === FLOWER && score !== undefined
        ? [...grid[s]!].sort((a, b) => score[b]! - score[a]! || a - b)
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
        if (x < lo[k]!) {
          lo[k] = x
        }
        if (x > hi[k]!) {
          hi[k] = x
        }
      }
    }
    return { lo, hi }
  }
  const ranges = FREE.map((s) => slotRange(cols[s]!))
  /**
   * The range of the *sum* over the last `count` slots of `FREE`: each
   * slot contributes its own min and max, so the total is the sum of the
   * per-slot ranges (a single-piece range would be too tight, and the search
   * would prune blocks that hold the answer).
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
    return { lo, hi }
  }

  const free1 = range(1)
  // the lane fills add a block's sums to these, one add per key and lane fewer
  // than adding the plume range there; the sums round differently in the last
  // bit, which the padded comparison of the bounds (`hopelessLane`) absorbs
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
    builds,
    // filled in by `prepareKernel`, which numbers the grids' items across a job
    items: 0,
    first: 0,
    order: identity(arena.ints(cols[SANDS]!.n * cols[GOBLET]!.n)),
  }
}

function identity(order: Int32Array): Int32Array {
  for (let i = 0; i < order.length; i++) {
    order[i] = i
  }
  return order
}
