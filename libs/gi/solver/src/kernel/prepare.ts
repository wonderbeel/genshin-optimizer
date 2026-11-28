/**
 * The front of a solve: compile the problem, gather the per-slot stat rows,
 * climb to a starting floor, then walk every grid.
 */

import { allArtifactSlotKeys } from '@genshin-optimizer/gi/consts'
import type { OptNode } from '@genshin-optimizer/gi/wr'
import { optimize } from '@genshin-optimizer/gi/wr'
import type { ArtifactsBySlot } from '../common.js'
import { bound, hopeless, makeInterval } from './bounds.js'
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
import type { KernelBuild, KernelResult, Prepared } from './solve.js'
import { resultOf, Solve } from './solve.js'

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
   * A value `topN` builds elsewhere already reach (GOSolver's threshold), so the
   * search can skip what cannot beat it. Builds below it may still be returned.
   */
  floor?: number
  /** Climb to a floor of this problem's own first (default true). */
  seed?: boolean
}

/**
 * Programs by the node array they were lowered from. A worker solves filter
 * after filter with the same nodes, and optimizing and lowering them again per
 * filter was most of what a small filter cost.
 */
const PROGRAMS = new WeakMap<
  readonly OptNode[],
  { minimum: readonly number[]; p: Program }
>()

function programFor(
  nodes: readonly OptNode[],
  minimum: readonly number[]
): Program {
  const hit = PROGRAMS.get(nodes)
  if (
    hit !== undefined &&
    hit.minimum.length === minimum.length &&
    hit.minimum.every((m, i) => Object.is(m, minimum[i]))
  ) {
    return hit.p
  }
  const optimized = optimize(
    nodes.map((n) => n as never),
    {},
    () => false
  ) as unknown as OptNode[]
  const p = compileProgram(optimized, minimum)
  PROGRAMS.set(nodes, { minimum: [...minimum], p })
  return p
}

/**
 * Flower weights by program: every filter of a solve shares its program, and the
 * weights only order the flower slot, so the first filter's estimate serves the
 * rest instead of each filter walking every artifact again.
 */
const WEIGHTS = new WeakMap<Program, Float64Array>()

function weightsFor(
  p: Program,
  base: Float64Array,
  arts: ArtifactsBySlot
): Float64Array {
  let weights = WEIGHTS.get(p)
  if (weights === undefined) {
    weights = flowerWeights(p, base, arts)
    WEIGHTS.set(p, weights)
  }
  return weights
}

/**
 * The pieces' rows by program and artifacts: `ComputeWorker` passes the same
 * artifacts with every filter, so the rows are read once per solve.
 */
const ROWS = new WeakMap<Program, WeakMap<ArtifactsBySlot, PieceRows>>()

function rowsFor(
  p: Program,
  base: Float64Array,
  arts: ArtifactsBySlot
): PieceRows {
  let byArts = ROWS.get(p)
  if (byArts === undefined) {
    byArts = new WeakMap()
    ROWS.set(p, byArts)
  }
  let rows = byArts.get(arts)
  if (rows === undefined) {
    rows = pieceRows(p, arts, weightsFor(p, base, arts))
    byArts.set(arts, rows)
  }
  return rows
}

/**
 * The facts (`facts.ts`) of a solve by program and artifacts, over the box
 * every block's key sums lie in: per key, the base plus each slot's least and
 * greatest piece.
 */
const FACTS = new WeakMap<Program, WeakMap<ArtifactsBySlot, Facts>>()

function factsOf(
  p: Program,
  base: Float64Array,
  arts: ArtifactsBySlot,
  table: PieceRows
): Facts {
  let byArts = FACTS.get(p)
  if (byArts === undefined) {
    byArts = new WeakMap()
    FACTS.set(p, byArts)
  }
  let facts = byArts.get(arts)
  if (facts === undefined) {
    const nk = p.keys.length
    const keyLo = Float64Array.from(base)
    const keyHi = Float64Array.from(base)
    const keyNonneg = Array.from(base, (x) => x >= 0)
    for (const rows of table.rows) {
      const lo = new Float64Array(nk).fill(Number.POSITIVE_INFINITY)
      const hi = new Float64Array(nk).fill(Number.NEGATIVE_INFINITY)
      for (let i = 0; i < rows.length; i += nk) {
        for (let k = 0; k < nk; k++) {
          const x = rows[i + k]!
          lo[k] = Math.min(lo[k]!, x)
          hi[k] = Math.max(hi[k]!, x)
          if (!(x >= 0)) keyNonneg[k] = false
        }
      }
      for (let k = 0; k < nk; k++) {
        // a slot with no pieces leaves no block to bound
        if (lo[k]! <= hi[k]!) {
          keyLo[k] += lo[k]!
          keyHi[k] += hi[k]!
        }
      }
    }
    facts = factsFor(p, keyLo, keyHi, keyNonneg)
    byArts.set(arts, facts)
  }
  return facts
}

/**
 * Per key, how much the objective rises with it around an average build: a
 * forward difference over a tenth of the key's range in the flower slot, the
 * way go-gpu's `slot4_weights` orders its grouped slot. It only orders the
 * flower slot, so a poor estimate costs pruning, never correctness.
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
 * `g`'s (sands, goblet) blocks best first: by the upper bound of the objective
 * over each block, and blocks that cannot meet a constraint last. The floor only
 * rises as good builds are evaluated, so walking the most promising blocks first
 * lets every later block prune against a high floor: in input order, durin's
 * search depended on where its best pieces happened to sit (18 s in one order,
 * 3.7 s in another).
 */
function blockOrder(
  p: Program,
  base: Float64Array,
  g: Grid,
  arena: Arena
): Int32Array {
  const nk = p.keys.length
  const sands = g.cols[SANDS]!
  const goblet = g.cols[GOBLET]!
  const upper = arena.floats(sands.n * goblet.n)
  const iv = intervalFor(p)
  for (let a = 0; a < sands.n; a++) {
    for (let b = 0; b < goblet.n; b++) {
      for (let k = 0; k < nk; k++) {
        const pre =
          base[k]! + sands.rows[a * nk + k]! + goblet.rows[b * nk + k]!
        iv.lo[k] = pre + g.free3.lo[k]!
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

/** `blockOrder`'s interval, one per program: it is filled in full for each block. */
const INTERVALS = new WeakMap<Program, ReturnType<typeof makeInterval>>()

function intervalFor(p: Program) {
  let iv = INTERVALS.get(p)
  if (iv === undefined) {
    iv = makeInterval(p)
    INTERVALS.set(p, iv)
  }
  return iv
}

/** What every grid of a solve is prepared from. */
type Shared = {
  p: Program
  base: Float64Array
  table: PieceRows
  facts: Facts
}

function shared(input: KernelInput): Shared {
  const p = programFor(input.nodes, input.minimum)
  const base = new Float64Array(p.keys.length)
  for (let k = 0; k < p.keys.length; k++) {
    base[k] = input.arts.base[p.keys[k]!] ?? 0
  }
  const table = rowsFor(p, base, input.arts)
  return { p, base, table, facts: factsOf(p, base, input.arts, table) }
}

function prepareOne(
  s: Shared,
  grid: KernelInput['grids'][number],
  arena: Arena
): Grid {
  const g = gatherGrid(s.p, s.table, grid, arena)
  g.order = blockOrder(s.p, s.base, g, arena)
  return g
}

function buildsOf(grid: KernelInput['grids'][number]): number {
  return grid.reduce((n, pieces) => n * pieces.length, 1)
}

/**
 * `input` compiled and measured: the program, the per-key base stats and every
 * grid prepared for the bounds.
 */
export function prepareKernel(input: KernelInput): Prepared {
  const s = shared(input)
  const grids = input.grids.map((g) => prepareOne(s, g, new Arena()))
  return {
    p: s.p,
    base: s.base,
    facts: s.facts,
    grids,
    buildsCount: grids.reduce((n, g) => n + g.builds, 0),
  }
}

/**
 * A solve's state once the problem is compiled and the floor is set. The grids
 * are prepared one at a time as the walk reaches them (`walk`): a solve can
 * hold tens of thousands of small ones.
 */
function start(input: KernelInput) {
  const t0 = performance.now()
  const s = shared(input)
  const solve = new Solve(s, input.topN)
  if (input.floor !== undefined) {
    solve.raise(input.floor)
  }
  const tSeed = performance.now()
  if (input.seed !== false) {
    // the climb only looks at the largest grids
    const largest = input.grids
      .map((grid, i) => ({ i, builds: buildsOf(grid) }))
      .sort((a, b) => b.builds - a.builds)
      .slice(0, SEED_GRIDS)
      .map(({ i }) => prepareOne(s, input.grids[i]!, new Arena()))
    const seed = seedBound(s.p, s.base, largest, input.topN)
    if (seed !== undefined) {
      solve.seedFloor = seed
      solve.raise(seed)
    }
  }
  const buildsCount = input.grids.reduce((n, g) => n + buildsOf(g), 0)
  return { s, buildsCount, solve, t0, tSeed, tWalk: performance.now() }
}

/** Each grid of `input`, prepared in one arena that the next grid reuses. */
function* walk(s: Shared, input: KernelInput, solve: Solve) {
  const arena = new Arena()
  for (const grid of input.grids) {
    arena.reset()
    yield prepareOne(s, grid, arena)
    // the next grid overwrites this one's arrays: nothing of it may stay queued
    solve.flush()
  }
}

/**
 * The best `topN` builds of `input`, exact: every build in the answer was
 * evaluated, and a block was only skipped when its bound proved nothing in it can
 * reach the floor.
 */
export function solveKernel(input: KernelInput): KernelResult {
  const { s, buildsCount, solve, t0, tSeed, tWalk } = start(input)
  for (const g of walk(s, input, solve)) {
    solve.walkGrid(g)
  }
  solve.flush()
  const result = resultOf({ buildsCount }, solve, t0, tSeed, tWalk)
  solve.release()
  return result
}

/** Where a solve is, for a progress report. */
export type KernelProgress = {
  /** builds in the blocks walked so far, evaluated or skipped */
  covered: number
  /** builds evaluated so far; never more than `covered` */
  evaluated: number
  /** the best builds so far, best first, in the kernel's own values; live, read it during the call */
  top: readonly KernelBuild[]
}

export type KernelHooks = {
  /** milliseconds between reports; `Infinity` never reports nor pauses */
  interval: number
  progress?: (at: KernelProgress) => void
  /** after each report: let the host handle its messages */
  pause?: () => Promise<void>
  /** after each pause: a floor the host learned of meanwhile */
  floor?: () => number
}

/**
 * Blocks walked between two looks at the clock: a skipped block costs ~100 ns,
 * so a clock read per block would be noticeable, one per 16 is not.
 */
const CLOCK_EVERY = 16

/**
 * `solveKernel` that reports its progress every `hooks.interval` ms and, after
 * each report, waits for `hooks.pause` and raises its floor to `hooks.floor`, so
 * a worker can tell the others how far it got and take in their threshold
 * without waiting for the end of the solve. The same answer as `solveKernel`.
 */
export async function solveKernelAsync(
  input: KernelInput,
  hooks: KernelHooks
): Promise<KernelResult> {
  const { s, buildsCount, solve, t0, tSeed, tWalk } = start(input)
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
  solve.flush()
  const result = resultOf({ buildsCount }, solve, t0, tSeed, tWalk)
  solve.release()
  return result
}
