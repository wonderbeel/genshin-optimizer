/**
 * The generated passes must match the interpreted ones bit for bit.
 * `kernel.test.ts` only checks that a bound holds every value of a block, which
 * a too-wide bound also passes. The random inputs include the values the rules
 * branch on: NaN, the infinities, `-0`, and negatives (where `sum_frac` stops
 * being monotone and `mul` changes sign).
 */
import type { NumNode, OptNode } from '@genshin-optimizer/gi/wr'
import {
  constant,
  dynRead,
  frac,
  max,
  min,
  optimize,
  prod,
  res,
  sum,
  threshold,
} from '@genshin-optimizer/gi/wr'
import { describe, expect, test } from 'vitest'

import { bound, boundInterpreted, makeInterval } from './bounds.js'
import { generatedFor, intervalsFor, liveEnds } from './codegen.js'
import { evalInterpreted, Lanes } from './evaluate.js'
import { factsFor } from './facts.js'
import { Ivl } from './ivl.js'
import { LANES } from './ops.js'
import type { Program } from './program.js'
import { compileProgram } from './program.js'

/** Random trials per test. */
const TRIALS = 250

/** Values the rules branch on, mixed into the random ranges. */
const SPECIALS = [
  Number.NaN,
  Number.NEGATIVE_INFINITY,
  Number.POSITIVE_INFINITY,
  -0,
  0,
  1e-9,
  1e-300,
  1e300,
  -3.5,
  42.25,
  2400,
]

/**
 * A graph that uses every op of the lowering: `add`, `mul`, `min`, `max`,
 * `sum_frac`, `res`, a constant-branch `threshold` (`step`) and a `threshold`
 * whose threshold and branches are reads (`select`).
 */
function objective(): NumNode {
  const atk = dynRead('atk')
  const hp = dynRead('hp')
  const crit = dynRead('critRate')
  const weighted = sum(prod(atk, constant(1e8)), prod(hp, constant(1e4)), crit)
  return prod(
    weighted,
    res(frac(hp, atk)),
    max(constant(1), min(crit, constant(30), constant(2))),
    sum(
      constant(1),
      threshold(crit, constant(20), constant(0.001), constant(0))
    ),
    threshold(atk, hp, crit, constant(1))
  )
}

/** `nodes` lowered, with the last root the objective. */
function program(nodes: OptNode[], minimum: number[]): Program {
  return compileProgram(
    optimize(nodes, {}, () => false) as unknown as OptNode[],
    minimum
  )
}

/** A deterministic random source, so a failure is reproducible. */
function randomFrom(seed: number): () => number {
  let state = seed
  return () => {
    state = (state * 1103515245 + 12345) & 0x7fffffff
    return state / 0x7fffffff
  }
}

/** An end of a range: a special value now and then, a plain one otherwise. */
function end(random: () => number, scale: number): number {
  if (random() < 0.15) {
    return SPECIALS[Math.floor(random() * SPECIALS.length)]!
  }
  // ordered often enough to exercise the ordinary path, inverted sometimes
  const a = (random() - 0.2) * scale
  const b = (random() - 0.2) * scale
  return random() < 0.8 ? Math.min(a, b) : Math.max(a, b)
}

/** Every position where `got` and `expected` differ, as `label: got != expected`. */
function differences(
  got: Float64Array,
  expected: Float64Array,
  label: string
): string[] {
  const out: string[] = []
  for (let i = 0; i < expected.length; i++) {
    // Object.is: `-0` against `0` is a difference, NaN against NaN is not
    if (!Object.is(got[i], expected[i])) {
      out.push(`${label}[${i}] ${got[i]} != ${expected[i]}`)
      if (out.length === 8) {
        break
      }
    }
  }
  return out
}

/** The per-key ranges to feed one trial. */
function keyRanges(
  p: Program,
  random: () => number
): { lo: Float64Array; hi: Float64Array } {
  const lo = new Float64Array(p.keys.length)
  const hi = new Float64Array(p.keys.length)
  for (let k = 0; k < p.keys.length; k++) {
    lo[k] = end(random, 2400)
    hi[k] = end(random, 2400)
  }
  return { lo, hi }
}

describe('generated passes', () => {
  const programs = [
    program([objective() as OptNode], [Number.NEGATIVE_INFINITY]),
    // a constrained root, so the constraint slots are part of the comparison
    program(
      [dynRead('critRate') as OptNode, objective() as OptNode],
      [300, Number.NEGATIVE_INFINITY]
    ),
  ]

  test('scalar bound matches the interpreted pass', () => {
    for (const p of programs) {
      const random = randomFrom(0x2545f491)
      for (let trial = 0; trial < TRIALS; trial++) {
        const keys = keyRanges(p, random)
        const got = makeInterval(p)
        const want = makeInterval(p)
        for (const iv of [got, want]) {
          iv.lo.set(keys.lo, 0)
          iv.hi.set(keys.hi, 0)
        }
        bound(p, got)
        boundInterpreted(p, want)
        expect(differences(got.lo, want.lo, 'lo')).toEqual([])
        expect(differences(got.hi, want.hi, 'hi')).toEqual([])
      }
    }
  })

  test('lane evaluator matches the interpreted pass', () => {
    for (const p of programs) {
      const random = randomFrom(0x9e3779b9)
      for (let trial = 0; trial < TRIALS; trial++) {
        const keys = keyRanges(p, random)
        const got = new Lanes(p)
        const want = new Lanes(p)
        for (let k = 0; k < p.keys.length; k++) {
          for (let j = 0; j < LANES; j++) {
            // one value per key per build, drawn the same way as a range end
            const value = j % 2 === 0 ? keys.lo[k]! : keys.hi[k]!
            got.data[k * LANES + j] = value
            want.data[k * LANES + j] = value
          }
        }
        got.eval(p)
        evalInterpreted(p, want.data)
        expect(differences(got.data, want.data, 'value')).toEqual([])
      }
    }
  })

  // the generated pass checks for NaN only where one can appear, so a missed
  // case shows up here
  test('interval lanes match the interpreted pass', () => {
    for (const p of programs) {
      const random = randomFrom(0x51ed270b)
      for (let trial = 0; trial < TRIALS / 5; trial++) {
        const got = new Ivl(p)
        const want = new Ivl(p)
        for (let j = 0; j < LANES; j++) {
          const keys = keyRanges(p, random)
          for (let k = 0; k < p.keys.length; k++) {
            for (const iv of [got, want]) {
              iv.lo[k * LANES + j] = keys.lo[k]!
              iv.hi[k * LANES + j] = keys.hi[k]!
            }
          }
        }
        got.run(generatedFor(p).intervals)
        want.runInterpreted(p)
        expect(differences(got.lo, want.lo, 'lo')).toEqual([])
        expect(differences(got.hi, want.hi, 'hi')).toEqual([])
      }
    }
  })
  /**
   * Only the high ends of the objective and constraints are compared: they are
   * all the search reads, and the pass skips the other ends (`liveEnds`).
   * Blocks are drawn inside the facts' key box. Non-negative boxes exercise the
   * short forms of `mul` and `sum_frac`; boxes with negative or infinite ends
   * must not take them.
   */
  test("interval lanes for a solve's facts match the interpreted pass", () => {
    const boxes = [
      { lo: [0, 0, 0], hi: [2400, 50000, 300], nonneg: true },
      { lo: [10, 100, 1], hi: [2400, 50000, 300], nonneg: true },
      { lo: [-50, -400, -3], hi: [2400, 50000, 300], nonneg: false },
      {
        lo: [-50, 0, Number.NEGATIVE_INFINITY],
        hi: [2400, 50000, 300],
        nonneg: false,
      },
    ]
    const atk = dynRead('atk')
    const hp = dynRead('hp')
    const crit = dynRead('critRate')
    // products, where the short form differs from the four products once an
    // end is negative, and a threshold that falls as its stat rises
    const products = program(
      [
        frac(hp, atk) as OptNode,
        sum(
          threshold(crit, constant(20), constant(0), constant(5)),
          crit
        ) as OptNode,
        prod(sum(atk, crit), hp, max(crit, constant(2))) as OptNode,
      ],
      [Number.NEGATIVE_INFINITY, 10, Number.NEGATIVE_INFINITY]
    )
    for (const p of [...programs, products]) {
      for (const box of boxes) {
        const random = randomFrom(0x7f4a7c15)
        const nk = p.keys.length
        const keyLo = Float64Array.from(
          { length: nk },
          (_, k) => box.lo[k % 3]!
        )
        const keyHi = Float64Array.from(
          { length: nk },
          (_, k) => box.hi[k % 3]!
        )
        const keyNonneg = Array.from(
          { length: nk },
          (_, k) => box.nonneg || box.lo[k % 3]! >= 0
        )
        const facts = factsFor(p, keyLo, keyHi, keyNonneg)
        const pass = intervalsFor(p, facts)
        const live = liveEnds(p, facts)
        const read = [p.objective, ...p.constraints.map((c) => c.slot)]
        /** the high ends the search reads, lane by lane */
        const searched = (hi: Float64Array) =>
          Float64Array.from(
            read.flatMap((s) => [...hi.subarray(s * LANES, (s + 1) * LANES)])
          )
        for (let trial = 0; trial < TRIALS / 5; trial++) {
          const got = new Ivl(p)
          const want = new Ivl(p)
          for (let j = 0; j < LANES; j++) {
            for (let k = 0; k < nk; k++) {
              // a block's range: two points of the box, in order
              const at = (x: number) =>
                Number.isFinite(keyLo[k]!)
                  ? keyLo[k]! + x * (keyHi[k]! - keyLo[k]!)
                  : keyHi[k]! - x * 1e6
              const [a, b] = [at(random()), at(random())].sort((x, y) => x - y)
              // the box's own ends now and then
              const l = random() < 0.1 ? keyLo[k]! : a!
              const h = random() < 0.1 ? keyHi[k]! : b!
              for (const iv of [got, want]) {
                iv.lo[k * LANES + j] = l
                iv.hi[k * LANES + j] = h
              }
            }
          }
          got.run(pass)
          want.runInterpreted(p)
          expect(
            differences(searched(got.hi), searched(want.hi), 'hi')
          ).toEqual([])
          expect(live.hi[p.objective]).toBe(1)
        }
      }
    }
  })

  test('does not take endwise step when threshold is NaN and clears nonneg on 0 * Inf', () => {
    const crit = dynRead('critRate')
    const nanStep = program(
      [
        threshold(
          crit,
          constant(Number.NaN),
          constant(10),
          constant(1)
        ) as OptNode,
      ],
      [Number.NEGATIVE_INFINITY]
    )
    const factsStep = factsFor(
      nanStep,
      new Float64Array([0]),
      new Float64Array([100]),
      [true]
    )
    const pass = intervalsFor(nanStep, factsStep)
    const got = new Ivl(nanStep)
    const want = new Ivl(nanStep)
    for (let j = 0; j < LANES; j++) {
      got.lo[j] = 10
      got.hi[j] = 20
      want.lo[j] = 10
      want.hi[j] = 20
    }
    got.run(pass)
    want.runInterpreted(nanStep)
    const obj = nanStep.objective * LANES
    expect(
      differences(
        got.hi.subarray(obj, obj + LANES),
        want.hi.subarray(obj, obj + LANES),
        'hi'
      )
    ).toEqual([])
    expect(got.hi[obj]).toBe(10)

    const atk = dynRead('atk')
    const hp = dynRead('hp')
    const mulZeroInf = program(
      [prod(atk, hp) as OptNode],
      [Number.NEGATIVE_INFINITY]
    )
    const factsMul = factsFor(
      mulZeroInf,
      new Float64Array([0, 0]),
      new Float64Array([0, Number.POSITIVE_INFINITY]),
      [true, true]
    )
    expect(factsMul.lo[mulZeroInf.objective]).toBe(Number.NEGATIVE_INFINITY)
    expect(factsMul.nonneg[mulZeroInf.objective]).toBe(0)
  })
})
