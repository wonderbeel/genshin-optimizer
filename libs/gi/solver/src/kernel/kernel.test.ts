/**
 * The kernel against brute force: every build of a small space is scored with
 * `precompute` and compared with what the search returns. The search may only
 * skip a block it can prove cannot win, so a wrong bound, slot order or index
 * mapping shows up as a missing or extra build.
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

import { bound, makeInterval } from './bounds.js'
import { Lanes } from './evaluate.js'
import type { KernelInput, KernelResult } from './index.js'
import { solveKernelAsync } from './index.js'
import { LANES, upper } from './ops.js'
import { compileProgram } from './program.js'

/** The kernel's whole answer, without progress reports. */
const solve = (input: KernelInput) =>
  solveKernelAsync(input, { interval: Number.POSITIVE_INFINITY })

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
    const value = values[nodes.length - 1]!
    if (Number.isNaN(value)) {
      return
    }
    out.push({
      value,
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
  test('matches brute force on a small space', async () => {
    const arts = artsWith(PIECES_PER_SLOT)
    const nodes = optimize([objective() as OptNode], {}, () => false)
    const minimum = [Number.NEGATIVE_INFINITY]
    const truth = bruteForce(nodes, minimum, arts)
    const got = await solve({
      nodes,
      minimum,
      arts,
      grids: wholeGrid(arts),
      topN: TOP_N,
    })

    expect(got.buildsCount).toBe(PIECES_PER_SLOT ** 5)
    expectTopN(truth, got, arts)
  })

  test('enforces a constraint', async () => {
    const arts = artsWith(PIECES_PER_SLOT)
    const crit = dynRead('critRate')
    const nodes = optimize(
      [crit as OptNode, objective() as OptNode],
      {},
      () => false
    )
    // crit totals run 96..407 in this space, so the constraint removes builds
    const minimum = [300, Number.NEGATIVE_INFINITY]
    const truth = bruteForce(nodes, minimum, arts)
    const got = await solve({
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

  /** Indices map back through each grid, as with the filters `artSetPerm` produces. */
  test('walks several grids', async () => {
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
    const got = await solve({ nodes, minimum, arts, grids, topN: TOP_N })

    expect(got.buildsCount).toBe(PIECES_PER_SLOT ** 5)
    expectTopN(truth, got, arts)
  })

  /**
   * A random point inside random per-key ranges, evaluated, must lie inside
   * `bound()`'s range plus the search's padding.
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

  test('stays exact once the flush batches wrap', async () => {
    const arts = artsWith(6)
    const nodes = optimize([objective() as OptNode], {}, () => false)
    const minimum = [Number.NEGATIVE_INFINITY]
    const truth = bruteForce(nodes, minimum, arts)
    const got = await solve({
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

  /** 60 plume pieces span several plume groups, which are bounded per row. */
  test('bounds the plume slot in groups and stays exact', async () => {
    const arts = artsWith(4)
    arts.values.plume = [...Array(60).keys()].map((i) => piece('plume', i, 1))
    const nodes = optimize([objective() as OptNode], {}, () => false)
    const minimum = [Number.NEGATIVE_INFINITY]
    const got = await solve({
      nodes,
      minimum,
      arts,
      grids: wholeGrid(arts),
      topN: TOP_N,
    })
    expect(got.buildsCount).toBe(4 ** 4 * 60)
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
      await solve({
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
   * Every flower and circlet gets a twin with the same stats, so each value is
   * shared by four builds, and a top 6 cuts through a group of ties. The kept
   * builds must be the ones with the lowest indices.
   */
  test('ranks ties by artifact index', async () => {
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

    const got = await solve({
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
   * NaN fails a constraint or the floor, as in GOSolver. `frac(x, x)` over a key
   * no piece has is 0 / 0 for every build.
   */
  test('drops builds whose constraint or objective is NaN', async () => {
    const arts = artsWith(PIECES_PER_SLOT)
    const none = dynRead('none')
    const nan = frac(none, none)
    const run = (roots: NumNode[], minimum: number[]) =>
      solve({
        nodes: optimize(roots as OptNode[], {}, () => false),
        minimum,
        arts,
        grids: wholeGrid(arts),
        topN: TOP_N,
      })

    expect(
      (await run([nan, objective()], [0, Number.NEGATIVE_INFINITY])).builds
    ).toEqual([])
    expect((await run([nan], [Number.NEGATIVE_INFINITY])).builds).toEqual([])
  })

  test('handles constant formulas with zero dynamic keys', async () => {
    const arts = artsWith(PIECES_PER_SLOT)
    const nodes = optimize([constant(42) as OptNode], {}, () => false)
    const got = await solve({
      nodes,
      minimum: [Number.NEGATIVE_INFINITY],
      arts,
      grids: wholeGrid(arts),
      topN: TOP_N,
    })
    expect(got.builds).toHaveLength(TOP_N)
    expect(got.builds.map((b) => b.value)).toEqual([42, 42, 42, 42])
    // distinct builds ranked by index, not piece 0 repeated
    expect(got.builds.map((b) => b.i)).toEqual([
      [0, 0, 0, 0, 0],
      [0, 0, 0, 0, 1],
      [0, 0, 0, 0, 2],
      [0, 0, 0, 1, 0],
    ])
  })

  test('stays exact when a piece carries a NaN stat', async () => {
    const arts = artsWith(PIECES_PER_SLOT)
    arts.values.flower[1] = {
      ...arts.values.flower[1]!,
      values: { ...arts.values.flower[1]!.values, atk: Number.NaN },
    }
    const nodes = optimize([objective() as OptNode], {}, () => false)
    const minimum = [Number.NEGATIVE_INFINITY]
    const truth = bruteForce(nodes, minimum, arts)
    const got = await solve({
      nodes,
      minimum,
      arts,
      grids: wholeGrid(arts),
      topN: TOP_N,
    })
    expectTopN(truth, got, arts)

    // A NaN input to `threshold` takes the fail branch (finite!), so `slotRange`
    // and `runsOf` must propagate NaN instead of ignoring it and pruning the build.
    const nanFallback = threshold(
      dynRead('atk'),
      constant(100),
      constant(10),
      constant(500)
    )
    const stepNodes = optimize([nanFallback as OptNode], {}, () => false)
    const stepTruth = bruteForce(stepNodes, minimum, arts)
    const stepGot = await solve({
      nodes: stepNodes,
      minimum,
      arts,
      grids: wholeGrid(arts),
      topN: TOP_N,
    })
    expectTopN(stepTruth, stepGot, arts)
  })

  test('matches precompute at float constraint and step boundaries across sum orders', async () => {
    // 0.05 + 0.1 + 0.1 + 0.2 + 0.1 + 0.15 = 0.7000000000000001 in canonical order,
    // but 0.7 in SLOT_ORDER and in (base+sands+goblet+circlet)+(flower+plume).
    // Swapping the weights reverses the 1-ULP difference.
    const cutoff = 0.7000000000000001
    const mk = (
      id: string,
      critRate: number,
      atk: number
    ): ArtifactBuildData => ({
      id,
      values: { critRate, atk },
    })
    const arts: ArtifactsBySlot = {
      base: { critRate: 0.05, atk: 100 },
      values: {
        // Piece 0 of every slot: canon=cutoff (passes), SLOT_ORDER=0.7 (fails), atk moderate
        // Piece 1 of every slot: canon=0.7 (fails), SLOT_ORDER=cutoff (passes), atk huge
        // Piece 2 of every slot: safely feasible fallback with lower atk
        flower: [mk('f0', 0.1, 100), mk('f1', 0.2, 500), mk('f2', 0.2, 10)],
        plume: [mk('p0', 0.1, 100), mk('p1', 0.15, 500), mk('p2', 0.2, 10)],
        sands: [mk('s0', 0.2, 100), mk('s1', 0.1, 500), mk('s2', 0.2, 10)],
        goblet: [mk('g0', 0.1, 100), mk('g1', 0.1, 500), mk('g2', 0.2, 10)],
        circlet: [mk('c0', 0.15, 100), mk('c1', 0.1, 500), mk('c2', 0.2, 10)],
      },
    }

    // 1) Constraint boundary: piece-1 combo must NOT pass and prune piece-0 combo,
    //    and piece-0 combo must NOT be rejected for rounding to 0.7 in SLOT_ORDER.
    const crit = dynRead('critRate')
    const atk = dynRead('atk')
    const constrainedNodes = optimize(
      [crit as OptNode, atk as OptNode],
      {},
      () => false
    )
    const constrainedMin = [cutoff, Number.NEGATIVE_INFINITY]
    const constrainedTruth = bruteForce(constrainedNodes, constrainedMin, arts)
    const constrainedGot = await solve({
      nodes: constrainedNodes,
      minimum: constrainedMin,
      arts,
      grids: wholeGrid(arts),
      topN: TOP_N,
    })
    expectTopN(constrainedTruth, constrainedGot, arts)

    // 2) Discontinuous step boundary: piece-0 combo triggers +10000 in canonical
    //    order even though grouped/SLOT_ORDER sums round 1 ULP below `cutoff`.
    const stepObj = sum(
      atk,
      threshold(crit, constant(cutoff), constant(10000), constant(0))
    )
    const stepNodes = optimize([stepObj as OptNode], {}, () => false)
    const stepMin = [Number.NEGATIVE_INFINITY]
    const stepTruth = bruteForce(stepNodes, stepMin, arts)
    const stepGot = await solve({
      nodes: stepNodes,
      minimum: stepMin,
      arts,
      grids: wholeGrid(arts),
      topN: TOP_N,
    })
    expectTopN(stepTruth, stepGot, arts)
  })

  test('handles negative objectives, topN = 0, and non-finite upper bounds', async () => {
    expect(upper(Number.NEGATIVE_INFINITY)).toBe(Number.NEGATIVE_INFINITY)
    expect(upper(Number.POSITIVE_INFINITY)).toBe(Number.POSITIVE_INFINITY)

    const arts = artsWith(PIECES_PER_SLOT)
    const negObj = prod(constant(-1), dynRead('atk'))
    const nodes = optimize([negObj as OptNode], {}, () => false)
    const minimum = [Number.NEGATIVE_INFINITY]
    const truth = bruteForce(nodes, minimum, arts)
    const got = await solve({
      nodes,
      minimum,
      arts,
      grids: wholeGrid(arts),
      topN: TOP_N,
    })
    expectTopN(truth, got, arts)

    const empty = await solve({
      nodes,
      minimum,
      arts,
      grids: wholeGrid(arts),
      topN: 0,
    })
    expect(empty.builds).toEqual([])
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
