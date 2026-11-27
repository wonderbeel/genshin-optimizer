/**
 * The front of a solve: compile the problem, gather the per-slot stat rows,
 * climb to a starting floor, then walk every grid.
 */

import type { OptNode } from '@genshin-optimizer/gi/wr'
import { optimize } from '@genshin-optimizer/gi/wr'
import type { ArtifactsBySlot } from '../common.js'

import { CIRCLET, FLOWER, GOBLET, PLUME, prepareGrid, SANDS } from './grid.js'
import type { Program } from './program.js'
import { compileProgram } from './program.js'
import { seedBound } from './seed.js'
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
 * `input` compiled and measured: the program, the per-key base stats and every
 * grid prepared for the bounds.
 */
export function prepareKernel(input: KernelInput): Prepared {
  const p = programFor(input.nodes, input.minimum)

  const base = new Float64Array(p.keys.length)
  for (let k = 0; k < p.keys.length; k++) {
    base[k] = input.arts.base[p.keys[k]!] ?? 0
  }

  const grids = input.grids.map((g) => prepareGrid(p, input.arts, g))
  return {
    p,
    base,
    grids,
    buildsCount: grids.reduce((n, g) => n + g.builds, 0),
  }
}

/** A solve's state once the problem is compiled and the floor is set. */
function start(input: KernelInput) {
  const t0 = performance.now()
  const prep = prepareKernel(input)
  const solve = new Solve(prep, input.topN)
  if (input.floor !== undefined) {
    solve.raise(input.floor)
  }
  const tSeed = performance.now()
  const seed =
    input.seed === false
      ? undefined
      : seedBound(prep.p, prep.base, prep.grids, input.topN)
  if (seed !== undefined) {
    solve.raise(seed)
  }
  return { prep, solve, t0, tSeed, tWalk: performance.now() }
}

/**
 * The best `topN` builds of `input`, exact: every build in the answer was
 * evaluated, and a block was only skipped when its bound proved nothing in it can
 * reach the floor.
 */
export function solveKernel(input: KernelInput): KernelResult {
  const { prep, solve, t0, tSeed, tWalk } = start(input)
  for (const g of prep.grids) {
    solve.walkGrid(g)
  }
  solve.flush()
  const result = resultOf(prep, solve, t0, tSeed, tWalk)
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
  const { prep, solve, t0, tSeed, tWalk } = start(input)
  let covered = 0
  let walked = 0
  let last = performance.now()
  for (const g of prep.grids) {
    const block = g.cols[CIRCLET]!.n * g.cols[FLOWER]!.n * g.cols[PLUME]!.n
    const goblets = g.cols[GOBLET]!.n
    for (let a = 0; a < g.cols[SANDS]!.n; a++) {
      for (let b = 0; b < goblets; b++) {
        solve.walkItem(g, a, b)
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
  }
  solve.flush()
  const result = resultOf(prep, solve, t0, tSeed, tWalk)
  solve.release()
  return result
}
