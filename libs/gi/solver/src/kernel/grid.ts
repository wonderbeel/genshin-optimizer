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
  /** the flower slot, key-major like `batch`, for filling the row lanes */
  flowerT: Float64Array
  /** per key, the range of the sum over the free slots of each bound stage */
  free3: KeyRange
  free2: KeyRange
  free1: KeyRange
  /** the flower slot in runs of `GROUP`, so a hopeless run costs one bound */
  groups: Group[]
  /** the flower groups' ranges key-major, `[k * groups.length + i]`, for the group lanes */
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
function runsOf(col: Column, nk: number, run: number): Group[] {
  const groups: Group[] = []
  for (let first = 0; first < col.n; first += run) {
    const len = Math.min(run, col.n - first)
    const lo = new Float64Array(nk).fill(Number.POSITIVE_INFINITY)
    const hi = new Float64Array(nk).fill(Number.NEGATIVE_INFINITY)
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
 * `idx` best first by `score`, ties by index. The flower slot is walked in runs
 * of `GROUP`, and a run of similar pieces has a tight range: its bound cuts more
 * runs, and the best pieces come first, which raises the floor early.
 */
function byScore(
  idx: readonly number[],
  score: (i: number) => number
): number[] {
  const scored = idx.map((i) => ({ i, s: score(i) }))
  scored.sort((a, b) => b.s - a.s || a.i - b.i)
  return scored.map((x) => x.i)
}

/** Restrict `arts` to `grid`'s candidates and measure what the bounds need. */
export function prepareGrid(
  p: Program,
  arts: ArtifactsBySlot,
  grid: readonly (readonly number[])[],
  flowerWeights?: Float64Array
): Grid {
  const nk = p.keys.length
  const cols = allArtifactSlotKeys.map((slotKey, s): Column => {
    const all = arts.values[slotKey]
    const idx =
      s === FLOWER && flowerWeights !== undefined
        ? byScore(grid[s]!, (i) => {
            let score = 0
            for (let k = 0; k < nk; k++) {
              score += flowerWeights[k]! * (all[i]!.values[p.keys[k]!] ?? 0)
            }
            return score
          })
        : grid[s]!
    const rows = new Float64Array(idx.length * nk)
    const back = new Int32Array(idx.length)
    for (let i = 0; i < idx.length; i++) {
      const piece = all[idx[i]!]!
      back[i] = idx[i]!
      for (let k = 0; k < nk; k++) {
        rows[i * nk + k] = piece.values[p.keys[k]!] ?? 0
      }
    }
    return { n: idx.length, rows, back }
  })

  /** `col` key-major: one key's run of candidates is contiguous */
  const transposed = (col: Column): Float64Array => {
    const out = new Float64Array(nk * col.n)
    for (let i = 0; i < col.n; i++) {
      for (let k = 0; k < nk; k++) {
        out[k * col.n + i] = col.rows[i * nk + k]!
      }
    }
    return out
  }
  const batch = transposed(cols[PLUME]!)
  const flowerT = transposed(cols[FLOWER]!)

  /**
   * The range of the *sum* over `slots`: each slot contributes its own min and
   * max, so the total is the sum of the per-slot ranges (a single-piece range
   * would be too tight, and the search would prune blocks that hold the answer).
   */
  const range = (slots: readonly number[]): KeyRange => {
    const lo = new Float64Array(nk)
    const hi = new Float64Array(nk)
    for (const s of slots) {
      const col = cols[s]!
      // an empty slot makes the grid empty, so its range cannot matter
      if (col.n === 0) {
        continue
      }
      for (let k = 0; k < nk; k++) {
        let low = Number.POSITIVE_INFINITY
        let high = Number.NEGATIVE_INFINITY
        for (let i = 0; i < col.n; i++) {
          const x = col.rows[i * nk + k]!
          if (x < low) {
            low = x
          }
          if (x > high) {
            high = x
          }
        }
        lo[k] += low
        hi[k] += high
      }
    }
    return { lo, hi }
  }

  const groups = runsOf(cols[FLOWER]!, nk, GROUP)
  const groupLoT = new Float64Array(nk * groups.length)
  const groupHiT = new Float64Array(nk * groups.length)
  groups.forEach((group, i) => {
    for (let k = 0; k < nk; k++) {
      groupLoT[k * groups.length + i] = group.lo[k]!
      groupHiT[k * groups.length + i] = group.hi[k]!
    }
  })
  const circletGroups = runsOf(cols[CIRCLET]!, nk, CIRCLET_GROUP)

  const builds = cols.reduce((n, c) => n * c.n, 1)
  return {
    cols,
    batch,
    flowerT,
    free3: range([CIRCLET, FLOWER, PLUME]),
    free2: range([FLOWER, PLUME]),
    free1: range([PLUME]),
    groups,
    groupLoT,
    groupHiT,
    circletGroups,
    builds,
    // filled in by `prepareKernel`, which numbers the grids' items across a job
    items: 0,
    first: 0,
    order: Int32Array.from(
      { length: cols[SANDS]!.n * cols[GOBLET]!.n },
      (_, i) => i
    ),
  }
}
