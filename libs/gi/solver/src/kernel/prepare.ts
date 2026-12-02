/**
 * The entry points of a solve: compile the problem, gather the per-slot stat
 * rows, climb to a starting floor, then walk every grid.
 */

import { allArtifactSlotKeys } from '@genshin-optimizer/gi/consts'
import type { OptNode } from '@genshin-optimizer/gi/wr'
import { optimize } from '@genshin-optimizer/gi/wr'
import type { ArtifactsBySlot } from '../common.js'
import type { Interval } from './bounds.js'
import { bound, hopeless, makeInterval } from './bounds.js'
import { intervalsFor, liveEnds } from './codegen.js'
import { Lanes } from './evaluate.js'
import type { Facts } from './facts.js'
import { factsFor } from './facts.js'
import type { Grid, PieceRows } from './grid.js'
import {
  Arena,
  CIRCLET,
  FLOWER,
  GOBLET,
  gatherGrid,
  PLUME,
  pieceRows,
  SANDS,
} from './grid.js'
import { LANES } from './ops.js'
import type { Program } from './program.js'
import { compileProgram } from './program.js'
import { SEED_GRIDS, seedBound } from './seed.js'
import type {
  KernelBuild,
  KernelResult,
  SolveSetup,
  TieBreak,
} from './solve.js'
import { resultOf, Solve } from './solve.js'

/** Outward rounding pad on non-integer key intervals (`<< facts.ts`'s `SLACK = 1e-9`). */
const KEY_SLACK_REL = 1e-11
const SAFE_INT_SUM = 2 ** 52

export type KernelInput = {
  /** `[...constraints, objective]`, as `ComputeWorker` holds them */
  nodes: readonly OptNode[]
  /** per root: the minimum a build must reach; non-finite means unconstrained */
  minimum: readonly number[]
  arts: ArtifactsBySlot
  /** disjoint candidate sets: per grid, per artifact slot, indices into `arts.values[slot]` */
  grids: readonly (readonly (readonly number[])[])[]
  topN: number
  /**
   * A value that `topN` builds elsewhere already reach (GOSolver's threshold).
   * The search skips what cannot beat it; builds below it may still be returned.
   */
  floor?: number
  /** Climb to a floor from this problem's own builds first (default true). */
  seed?: boolean
  /** Tie-breaker for builds with equal objective values (defaults to artifact index order). */
  tieBreak?: TieBreak
}

/**
 * Everything a solve's grids are prepared from that depends only on the nodes,
 * the minimums and the artifacts. A GOSolver worker lives for one solve and
 * passes the same ones with every filter, so the last one is kept: lowering
 * and generating again per filter would dominate the cost of a small filter.
 */
type Shared = SolveSetup & {
  /** outward rounding pad per key (0 for exact integer keys) */
  keySlack: Float64Array
  /** scratch interval for `blockOrder`, which fills it in full for each block */
  blockIv: Interval
}

let current:
  | {
      nodes: readonly OptNode[]
      minimum: readonly number[]
      arts: ArtifactsBySlot
      shared: Shared
    }
  | undefined

function sharedFor({ nodes, minimum, arts }: KernelInput): Shared {
  if (
    current?.nodes === nodes &&
    current.arts === arts &&
    current.minimum.length === minimum.length &&
    current.minimum.every((m, i) => Object.is(m, minimum[i]))
  ) {
    return current.shared
  }
  const optimized = optimize(
    nodes.map((n) => n as never),
    {},
    () => false
  ) as unknown as OptNode[]
  const p = compileProgram(optimized, minimum)
  const base = new Float64Array(p.keys.length)
  for (let k = 0; k < p.keys.length; k++) {
    base[k] = arts.base[p.keys[k]!] ?? 0
  }
  const table = pieceRows(p, arts, flowerWeights(p, base, arts))
  const { facts, keySlack, keyNonneg } = factsOf(p, base, table)
  const liveLo = liveEnds(p, facts).lo
  const keyLo = new Uint8Array(p.keys.length)
  for (let k = 0; k < p.keys.length; k++) {
    if (!liveLo[k]) continue
    keyLo[k] = keyNonneg[k] && keySlack[k]! > 0 ? 2 : 1
  }
  const shared: Shared = {
    p,
    base,
    table,
    intervals: intervalsFor(p, facts),
    keyLo,
    keyNonneg,
    keySlack,
    spare: [],
    blockIv: makeInterval(p),
  }
  current = { nodes, minimum: [...minimum], arts, shared }
  return shared
}

/**
 * The facts (`facts.ts`) of a solve, taken over the box that every block's key
 * sums lie in: per key, the base plus each slot's least and greatest piece.
 */
function factsOf(
  p: Program,
  base: Float64Array,
  table: PieceRows
): { facts: Facts; keySlack: Float64Array; keyNonneg: Uint8Array } {
  const nk = p.keys.length
  const keyLo = Float64Array.from(base)
  const keyHi = Float64Array.from(base)
  const keyAbs = Float64Array.from(base, (x) => Math.abs(x))
  const keyNonnegBool = Array.from(base, (x) => x >= 0)
  const keyInt = Array.from(base, (x) => Number.isInteger(x))
  for (const rows of table.rows) {
    if (rows.length === 0) continue
    const lo = new Float64Array(nk).fill(Number.POSITIVE_INFINITY)
    const hi = new Float64Array(nk).fill(Number.NEGATIVE_INFINITY)
    const maxAbs = new Float64Array(nk)
    for (let i = 0; i < rows.length; i += nk) {
      for (let k = 0; k < nk; k++) {
        const x = rows[i + k]!
        lo[k] = Math.min(lo[k]!, x)
        hi[k] = Math.max(hi[k]!, x)
        maxAbs[k] = Math.max(maxAbs[k]!, Math.abs(x))
        if (!(x >= 0)) keyNonnegBool[k] = false
        if (!Number.isInteger(x)) keyInt[k] = false
      }
    }
    for (let k = 0; k < nk; k++) {
      keyLo[k] += lo[k]!
      keyHi[k] += hi[k]!
      keyAbs[k] += maxAbs[k]!
    }
  }
  const keySlack = new Float64Array(nk)
  const keyNonneg = new Uint8Array(nk)
  for (let k = 0; k < nk; k++) {
    keyNonneg[k] = keyNonnegBool[k] ? 1 : 0
    if (keyInt[k] && keyAbs[k]! <= SAFE_INT_SUM) continue
    if (Number.isFinite(keyAbs[k]!)) {
      keySlack[k] = KEY_SLACK_REL * keyAbs[k]!
    }
  }
  const facts = factsFor(p, keyLo, keyHi, keyNonnegBool, keyAbs)
  return { facts, keySlack, keyNonneg }
}

/**
 * Per key, how much the objective rises with it around an average build: a
 * forward difference over a tenth of the key's range in the flower slot. The
 * weights only order the flower slot, so a poor estimate costs pruning, never
 * correctness.
 */
function flowerWeights(
  p: Program,
  base: Float64Array,
  arts: ArtifactsBySlot
): Float64Array {
  const nk = p.keys.length
  const weights = new Float64Array(nk)
  if (nk + 1 > LANES) {
    return weights
  }
  const lanes = new Lanes(p)
  const data = lanes.data
  for (let k = 0; k < nk; k++) {
    const key = p.keys[k]!
    // the average build: base stats plus each slot's mean
    let mean = base[k]!
    for (const slot of allArtifactSlotKeys) {
      const pieces = arts.values[slot]
      let sum = 0
      for (const piece of pieces) {
        sum += piece.values[key] ?? 0
      }
      mean += pieces.length > 0 ? sum / pieces.length : 0
    }
    let lo = Number.POSITIVE_INFINITY
    let hi = Number.NEGATIVE_INFINITY
    for (const piece of arts.values.flower) {
      const v = piece.values[key] ?? 0
      lo = Math.min(lo, v)
      hi = Math.max(hi, v)
    }
    const step = hi > lo ? (hi - lo) * 0.1 : 1e-9
    // lane j < nk moves key j by its step; lane nk is the average build
    for (let j = 0; j <= nk; j++) {
      data[k * LANES + j] = mean + (j === k ? step : 0)
    }
    weights[k] = step
  }
  lanes.eval(p)
  const objective = p.objective * LANES
  for (let k = 0; k < nk; k++) {
    const d = (data[objective + k]! - data[objective + nk]!) / weights[k]!
    weights[k] = Number.isFinite(d) ? d : 0
  }
  return weights
}

/**
 * `g`'s (sands, goblet) blocks best first, by the upper bound of the objective
 * over each block, with blocks that cannot meet a constraint last. The floor
 * only rises as good builds are evaluated, so walking the most promising blocks
 * first lets every later block prune against a high floor. In input order, the
 * search time depends on where the best pieces happen to sit.
 */
function blockOrder(s: Shared, g: Grid, arena: Arena): Int32Array {
  const { p, base, blockIv: iv, keyNonneg } = s
  const nk = p.keys.length
  const sands = g.cols[SANDS]!
  const goblet = g.cols[GOBLET]!
  const upper = arena.floats(sands.n * goblet.n)
  for (let a = 0; a < sands.n; a++) {
    for (let b = 0; b < goblet.n; b++) {
      for (let k = 0; k < nk; k++) {
        const pre =
          base[k]! + sands.rows[a * nk + k]! + goblet.rows[b * nk + k]!
        const l = pre + g.free3.lo[k]!
        iv.lo[k] = keyNonneg[k] && l < 0 ? 0 : l
        iv.hi[k] = pre + g.free3.hi[k]!
      }
      bound(p, iv)
      upper[a * goblet.n + b] = hopeless(p, iv, Number.NEGATIVE_INFINITY)
        ? Number.NEGATIVE_INFINITY
        : iv.hi[p.objective]!
    }
  }
  return g.order.sort((x, y) => upper[y]! - upper[x]! || x - y)
}

function prepareOne(
  s: Shared,
  grid: KernelInput['grids'][number],
  arena: Arena
): Grid {
  const g = gatherGrid(s.p, s.table, grid, arena, s.keySlack)
  g.order = blockOrder(s, g, arena)
  return g
}

function buildsOf(grid: KernelInput['grids'][number]): number {
  return grid.reduce((n, pieces) => n * pieces.length, 1)
}

/**
 * Compile the problem and set the starting floor. The grids themselves are
 * prepared one at a time as the walk reaches them (`walk`), since a solve can
 * hold tens of thousands of small ones.
 */
function start(input: KernelInput) {
  const s = sharedFor(input)
  const solve = new Solve(s, input.topN, input.tieBreak)
  if (input.floor !== undefined) {
    solve.raise(input.floor)
  }
  if (input.seed !== false) {
    // the largest grids hold most of the space, so the climb only looks at those
    const largest = input.grids
      .map((grid, i) => ({ i, builds: buildsOf(grid) }))
      .sort((a, b) => b.builds - a.builds)
      .slice(0, SEED_GRIDS)
      .map(({ i }) => prepareOne(s, input.grids[i]!, new Arena()))
    const seed = seedBound(s.p, s.base, largest, input.topN)
    if (seed !== undefined) {
      solve.raise(seed)
    }
  }
  const buildsCount = input.grids.reduce((n, g) => n + buildsOf(g), 0)
  return { s, buildsCount, solve }
}

/** Each grid of `input`, prepared in one arena that the next grid reuses. */
function* walk(s: Shared, input: KernelInput, solve: Solve) {
  const arena = new Arena()
  for (const grid of input.grids) {
    arena.reset()
    yield prepareOne(s, grid, arena)
    // the next grid reuses this one's arrays, so nothing of it may stay queued
    solve.flush()
  }
}

function finish(buildsCount: number, solve: Solve): KernelResult {
  solve.flush()
  const result = resultOf(buildsCount, solve)
  solve.release()
  return result
}

/** Where a solve is, for a progress report. */
export type KernelProgress = {
  /** builds in the blocks walked so far, evaluated or skipped */
  covered: number
  /** builds evaluated so far; never more than `covered` */
  evaluated: number
  /** the best builds so far, best first, in the kernel's own values; only valid during the call */
  top: readonly KernelBuild[]
}

export type KernelHooks = {
  /** ms between reports; `Infinity` never reports or pauses */
  interval: number
  progress?: (at: KernelProgress) => void
  /** after each report: let the host handle its messages */
  pause?: () => Promise<void>
  /** after each pause: a floor the host learned of meanwhile */
  floor?: () => number
}

/** Blocks walked between clock reads; a skipped block is cheap next to a clock read. */
const CLOCK_EVERY = 16

/**
 * The best `topN` builds of `input`, exact: every build in the answer was
 * evaluated, and a block was only skipped when its bound proved nothing in it
 * can reach the floor.
 *
 * Every `hooks.interval` ms it reports its progress, awaits `hooks.pause` and
 * raises its floor to `hooks.floor`, so a worker can share its progress and pick
 * up the other workers' threshold mid-solve.
 */
export async function solveKernelAsync(
  input: KernelInput,
  hooks: KernelHooks
): Promise<KernelResult> {
  const { s, buildsCount, solve } = start(input)
  let covered = 0
  let walked = 0
  let last = performance.now()
  for (const g of walk(s, input, solve)) {
    const block = g.cols[CIRCLET]!.n * g.cols[FLOWER]!.n * g.cols[PLUME]!.n
    const goblets = g.cols[GOBLET]!.n
    for (const item of g.order) {
      solve.walkItem(g, Math.floor(item / goblets), item % goblets)
      covered += block
      if (++walked % CLOCK_EVERY !== 0) continue
      if (performance.now() - last < hooks.interval) continue
      hooks.progress?.({
        covered,
        evaluated: solve.evaluated,
        top: solve.top,
      })
      if (hooks.pause) await hooks.pause()
      const floor = hooks.floor?.()
      if (floor !== undefined) solve.raise(floor)
      last = performance.now()
    }
  }
  return finish(buildsCount, solve)
}
