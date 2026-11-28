/**
 * The kernel against ground truth: every build of a small space enumerated with
 * upstream's own evaluator (`precompute`), compared with what the search returns.
 * The search may only skip a block it can prove cannot win, so a wrong bound, a
 * wrong slot order or a wrong index mapping shows up as a missing or extra build.
 */
import { allArtifactSlotKeys } from '@genshin-optimizer/gi/consts'
import type { NumNode, OptNode } from '@genshin-optimizer/gi/wr'
import {
  constant,
  dynRead,
  frac,
  max,
  min,
  optimize,
  precompute,
  prod,
  res,
  sum,
  threshold,
} from '@genshin-optimizer/gi/wr'
import { describe, expect, test } from 'vitest'
import type { ArtifactBuildData, ArtifactsBySlot } from '../common.js'

import type { KernelResult } from './index.js'
import {
  bound,
  compileProgram,
  LANES,
  Lanes,
  makeInterval,
  solveKernel,
} from './index.js'

const PIECES_PER_SLOT = 3
const TOP_N = 4

/** A deterministic stand-in for an artifact; values distinct enough not to tie. */
function piece(slot: string, i: number, slotIndex: number): ArtifactBuildData {
  // a cheap integer hash, plus a fractional part so no two pieces share a stat
  const h = slotIndex * 1013 + i * 7919 + slot.length * 31
  const stat = (scale: number, step: number) =>
    scale + ((h * step) % 1000) / 10 + ((h * (step + 3)) % 97) / 970
  return {
    id: `${slot}-${i}`,
    values: {
      atk: stat(10, 37),
      hp: stat(200, 53),
      critRate: stat(3, 11),
    },
  }
}

function artsWith(perSlot: number): ArtifactsBySlot {
  return {
    base: { atk: 340, hp: 4780, critRate: 5 },
    values: Object.fromEntries(
      allArtifactSlotKeys.map((slot, s) => [
        slot,
        [...Array(perSlot).keys()].map((i) => piece(slot, i, s)),
      ])
    ) as ArtifactsBySlot['values'],
  }
}

/**
 * A graph that uses every numeric op the lowering handles. The weighted sum keeps
 * values well apart while the rest exercises `res`, `frac`, `min`, `max` and a
 * constant-branch `threshold`.
 */
function objective(): NumNode {
  const atk = dynRead('atk')
  const hp = dynRead('hp')
  const crit = dynRead('critRate')
  const weighted = sum(prod(atk, constant(1e8)), prod(hp, constant(1e4)), crit)
  return prod(
    weighted,
    res(frac(hp, atk)),
    max(constant(1), min(crit, constant(30))),
    sum(
      constant(1),
      threshold(crit, constant(20), constant(0.001), constant(0))
    )
  )
}

type Truth = { value: number; ids: string }

/** Every build of `arts`, scored by `precompute` in `allArtifactSlotKeys` order. */
function bruteForce(
  nodes: OptNode[],
  minimum: number[],
  arts: ArtifactsBySlot
): Truth[] {
  const evaluate = precompute(nodes, arts.base, (f) => String(f.path[1]), 5)
  const cols = allArtifactSlotKeys.map((slot) => arts.values[slot])
  const out: Truth[] = []
  const buffer = [...Array(5).keys()].map((s) => cols[s]![0]!)
  const walk = (s: number) => {
    if (s < 5) {
      for (const art of cols[s]!) {
        buffer[s] = art
        walk(s + 1)
      }
      return
    }
    const values = evaluate(buffer as never)
    if (!minimum.every((m, i) => !Number.isFinite(m) || values[i]! >= m)) {
      return
    }
    out.push({
      value: values[nodes.length - 1]!,
      ids: buffer.map((a) => a.id).join('|'),
    })
  }
  walk(0)
  return out.sort((a, b) => b.value - a.value)
}

/** The whole space as one grid. */
function wholeGrid(arts: ArtifactsBySlot): number[][][] {
  return [allArtifactSlotKeys.map((slot) => [...arts.values[slot].keys()])]
}

function relative(a: number, b: number): number {
  return Math.abs(a - b) / Math.max(Math.abs(a), Math.abs(b), 1)
}

/**
 * `got` answers `truth`: the same values, and every returned build is a real
 * build of the space whose brute-forced value is the one the search reports.
 * Equal values make the identity of the builds ambiguous; their values are not.
 */
function expectTopN(
  truth: Truth[],
  got: KernelResult,
  arts: ArtifactsBySlot
): void {
  const known = new Map(truth.map((b) => [b.ids, b.value]))
  const expected = truth.slice(0, TOP_N).map((b) => b.value)
  expect(got.builds.length).toBe(expected.length)
  got.builds.forEach((build, i) => {
    const ids = allArtifactSlotKeys
      .map((slot, s) => arts.values[slot][build.i[s]!]!.id)
      .join('|')
    const real = known.get(ids)
    expect(real, `${ids} is not a build of the space`).toBeDefined()
    expect(relative(build.value, real!)).toBeLessThan(1e-9)
    expect(relative(build.value, expected[i]!)).toBeLessThan(1e-9)
  })
}

describe('kernel', () => {
  /**
   * What it tests: the search returns the same top N as an exhaustive evaluation
   * of a small space, over a graph with `prod`, `sum`, `min`, `max`, `frac`,
   * `res` and a constant-branch `threshold`.
   * How: brute force with `precompute`, compare values and the builds they belong to.
   */
  test('matches brute force on a small space', () => {
    const arts = artsWith(PIECES_PER_SLOT)
    const nodes = optimize([objective() as OptNode], {}, () => false)
    const minimum = [Number.NEGATIVE_INFINITY]
    const truth = bruteForce(nodes, minimum, arts)
    const got = solveKernel({
      nodes,
      minimum,
      arts,
      grids: wholeGrid(arts),
      topN: TOP_N,
    })

    expect(got.buildsCount).toBe(PIECES_PER_SLOT ** 5)
    expectTopN(truth, got, arts)
  })

  /**
   * What it tests: a constrained root is enforced exactly, and the search still
   * finds the best builds that meet it.
   * How: same space, with `critRate >= 22`; brute force filters the same way.
   */
  test('enforces a constraint', () => {
    const arts = artsWith(PIECES_PER_SLOT)
    const crit = dynRead('critRate')
    const nodes = optimize(
      [crit as OptNode, objective() as OptNode],
      {},
      () => false
    )
    // crit totals run 96..407 in this space, so the filter really cuts the space
    const minimum = [300, Number.NEGATIVE_INFINITY]
    const truth = bruteForce(nodes, minimum, arts)
    const got = solveKernel({
      nodes,
      minimum,
      arts,
      grids: wholeGrid(arts),
      topN: TOP_N,
    })

    expect(truth.length).toBeGreaterThan(TOP_N)
    expect(truth.length).toBeLessThan(PIECES_PER_SLOT ** 5)
    expectTopN(truth, got, arts)
  })

  /**
   * What it tests: a job split into several grids (what `artSetPerm` produces)
   * finds the same builds as one grid, mapping indices back through each grid.
   * How: partition the space on the flower slot, solve both halves in one call,
   * compare with the brute force over the union.
   */
  test('walks several grids', () => {
    const arts = artsWith(PIECES_PER_SLOT)
    const nodes = optimize([objective() as OptNode], {}, () => false)
    const minimum = [Number.NEGATIVE_INFINITY]
    const truth = bruteForce(nodes, minimum, arts)
    // flower {0, 1} and flower {2}: disjoint, together the whole space
    const grids = [[0, 1], [2]].map((flower) =>
      allArtifactSlotKeys.map((slot, s) =>
        s === 0 ? flower : [...arts.values[slot].keys()]
      )
    )
    const got = solveKernel({ nodes, minimum, arts, grids, topN: TOP_N })

    expect(got.buildsCount).toBe(PIECES_PER_SLOT ** 5)
    expectTopN(truth, got, arts)
  })

  /**
   * What it tests: the interval bound holds every value a build inside the ranges
   * can take (a wrong op would let the search skip a block that holds the answer).
   * How: random per-key ranges, `bound()`, then a real point inside the ranges,
   * evaluated through the lane evaluator; it must sit inside `[lo, hi]` plus the
   * search's padding.
   */
  test('interval bounds hold every value', () => {
    const nodes = optimize([objective() as OptNode], {}, () => false)
    const p = compileProgram(nodes, [Number.NEGATIVE_INFINITY])
    const iv = makeInterval(p)
    const lo = new Float64Array(p.keys.length)
    const hi = new Float64Array(p.keys.length)
    let seed = 12345
    const random = () =>
      (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff
    const pad = (v: number) => Math.abs(v) * 1e-9 + 1e-12

    for (let trial = 0; trial < 300; trial++) {
      // a range per key and a point inside it; stat sums are positive, which keeps
      // `frac`'s denominator away from zero
      const points = new Float64Array(p.keys.length)
      for (let k = 0; k < p.keys.length; k++) {
        const a = random() * 2400 + 1
        const b = a + random() * 2400
        lo[k] = a
        hi[k] = b
        points[k] = a + random() * (b - a)
      }
      iv.lo.set(lo, 0)
      iv.hi.set(hi, 0)
      bound(p, iv)
      const value = evalSlot(p, points, p.objective)
      expect(value).toBeGreaterThanOrEqual(
        iv.lo[p.objective]! - pad(iv.lo[p.objective]!)
      )
      expect(value).toBeLessThanOrEqual(
        iv.hi[p.objective]! + pad(iv.hi[p.objective]!)
      )
    }
  })

  /**
   * What it tests: a space with many builds still returns the exact top N, so the
   * block bounds and the floor never drop a winner.
   * How: 6 pieces per slot with 5 slots is 7 776 builds, brute-forced once.
   */
  test('stays exact once the flush batches wrap', () => {
    const arts = artsWith(6)
    const nodes = optimize([objective() as OptNode], {}, () => false)
    const minimum = [Number.NEGATIVE_INFINITY]
    const truth = bruteForce(nodes, minimum, arts)
    const got = solveKernel({
      nodes,
      minimum,
      arts,
      grids: wholeGrid(arts),
      topN: TOP_N,
    })

    expect(got.buildsCount).toBe(6 ** 5)
    expect(got.evaluated).toBeLessThanOrEqual(got.buildsCount)
    expectTopN(truth, got, arts)
  })

  /**
   * What it tests: with more plume pieces than one plume group holds, each
   * surviving row is bounded against the plume groups before evaluation, and the
   * top N stays exact, with and without a constraint.
   * How: 60 plume pieces, 4 in every other slot (15 360 builds), brute-forced.
   */
  test('bounds the plume slot in groups and stays exact', () => {
    const arts = artsWith(4)
    arts.values.plume = [...Array(60).keys()].map((i) => piece('plume', i, 1))
    const nodes = optimize([objective() as OptNode], {}, () => false)
    const minimum = [Number.NEGATIVE_INFINITY]
    const got = solveKernel({
      nodes,
      minimum,
      arts,
      grids: wholeGrid(arts),
      topN: TOP_N,
    })
    expect(got.buildsCount).toBe(4 ** 4 * 60)
    expect(got.stages.plumePasses).toBeGreaterThan(0)
    expectTopN(bruteForce(nodes, minimum, arts), got, arts)

    const constrained = optimize(
      [dynRead('critRate') as OptNode, objective() as OptNode],
      {},
      () => false
    )
    const limits = [22, Number.NEGATIVE_INFINITY]
    const truth = bruteForce(constrained, limits, arts)
    expect(truth.length).toBeGreaterThan(TOP_N)
    expectTopN(
      truth,
      solveKernel({
        nodes: constrained,
        minimum: limits,
        arts,
        grids: wholeGrid(arts),
        topN: TOP_N,
      }),
      arts
    )
  })

  /**
   * What it tests: equal values rank by artifact indices ascending, so which of
   * two tied builds is kept when the top N ends inside a group of ties does not
   * depend on the order the search met them in.
   * How: every flower and circlet gets a twin with the same stats, so each value
   * is shared by four builds; a top 6 keeps one whole group and half the next.
   */
  test('ranks ties by artifact index', () => {
    const arts = artsWith(PIECES_PER_SLOT)
    for (const slot of ['flower', 'circlet'] as const) {
      const pieces = arts.values[slot]
      arts.values[slot] = [
        ...pieces,
        ...pieces.map((a) => ({ ...a, id: `${a.id}-twin` })),
      ]
    }
    const nodes = optimize([objective() as OptNode], {}, () => false)
    const minimum = [Number.NEGATIVE_INFINITY]
    const evaluate = precompute(nodes, arts.base, (f) => String(f.path[1]), 5)
    const cols = allArtifactSlotKeys.map((slot) => arts.values[slot])
    const all: { value: number; i: number[] }[] = []
    const walk = (i: number[]) => {
      if (i.length === 5) {
        all.push({
          value: evaluate(i.map((x, s) => cols[s]![x]!) as never)[0]!,
          i,
        })
        return
      }
      cols[i.length]!.forEach((_, x) => walk([...i, x]))
    }
    walk([])
    const byIndex = (a: number[], b: number[]) => {
      const s = a.findIndex((x, k) => x !== b[k])
      return s < 0 ? 0 : a[s]! - b[s]!
    }
    all.sort((a, b) => b.value - a.value || byIndex(a.i, b.i))
    const expected = all.slice(0, 6)
    // the cut really falls inside a tie group
    expect(all[5]!.value).toBe(all[6]!.value)

    const got = solveKernel({
      nodes,
      minimum,
      arts,
      grids: wholeGrid(arts),
      topN: 6,
    })
    expect(got.builds.map((b) => b.i)).toEqual(expected.map((b) => b.i))
    got.builds.forEach((b, x) =>
      expect(relative(b.value, expected[x]!.value)).toBeLessThan(1e-9)
    )
  })

  /**
   * What it tests: a NaN constraint or objective fails, as in GOSolver
   * (`m <= value`, `value >= threshold`), instead of passing a `<` test.
   * How: `frac(x, x)` over a key no piece has is 0 / 0 for every build.
   */
  test('drops builds whose constraint or objective is NaN', () => {
    const arts = artsWith(PIECES_PER_SLOT)
    const none = dynRead('none')
    const nan = frac(none, none)
    const solve = (roots: NumNode[], minimum: number[]) =>
      solveKernel({
        nodes: optimize(roots as OptNode[], {}, () => false),
        minimum,
        arts,
        grids: wholeGrid(arts),
        topN: TOP_N,
      })

    expect(
      solve([nan, objective()], [0, Number.NEGATIVE_INFINITY]).builds
    ).toEqual([])
    expect(solve([nan], [Number.NEGATIVE_INFINITY]).builds).toEqual([])
  })
})

/** One build through the lowered program, lane 0 of a register file. */
function evalSlot(
  p: ReturnType<typeof compileProgram>,
  keySums: Float64Array,
  slot: number
): number {
  const lanes = new Lanes(p)
  // the register file is slot-major: one lane per slot, key `k` at `k * LANES`
  for (let k = 0; k < keySums.length; k++) {
    lanes.data[k * LANES] = keySums[k]!
  }
  lanes.eval(p)
  return lanes.data[slot * LANES]!
}
