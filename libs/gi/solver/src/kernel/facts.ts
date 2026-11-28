/**
 * What holds for every block a solve can bound, slot by slot: whether the slot's
 * range stays at or above zero, and whether it stays finite. The interval pass
 * is generated for them (`intervalsFor` in `codegen.ts`): a product of
 * non-negative ranges is the product of their ends, and an op whose inputs are
 * finite cannot make a NaN, so it needs no check. Damage formulas are mostly
 * sums and products of stats, and on them the generic pass spent most of its
 * time on the four products, the NaN checks and the min and max of a `mul`.
 *
 * The facts come from the solve's whole key box: every block's key ranges lie
 * inside it, and the interval rules are monotone (a narrower input gives a
 * narrower output), so what holds over the box holds over every block.
 */

import { bound, makeInterval } from './bounds.js'
import type { Program } from './program.js'

export type Facts = {
  /** per slot: the range never goes below zero (`-0` included) */
  nonneg: Uint8Array
  /** per slot: the range is finite, so never NaN */
  finite: Uint8Array
  /** per slot: the range over the whole box */
  lo: Float64Array
  hi: Float64Array
}

/**
 * Far enough below overflow that no sum or product of the ranges seen reaches
 * infinity, whatever order a block's sums were taken in.
 */
const HUGE = 1e300

/**
 * How far past the box a block's key sum may land: the box is summed in one
 * order and a block in another, which moves the ends by a few ulps.
 */
const SLACK = 1e-9

/**
 * The facts of `p` over key ranges `[keyLo, keyHi]`. `keyNonneg[k]` says every
 * term of key `k`'s sums (base and pieces) is non-negative, which keeps any sum
 * of them non-negative in any order.
 */
export function factsFor(
  p: Program,
  keyLo: Float64Array,
  keyHi: Float64Array,
  keyNonneg: readonly boolean[]
): Facts {
  const iv = makeInterval(p)
  const nonneg = new Uint8Array(p.slots)
  const finite = new Uint8Array(p.slots)
  const keyFinite: boolean[] = []
  for (let k = 0; k < p.keys.length; k++) {
    const slack = SLACK * (Math.abs(keyLo[k]!) + Math.abs(keyHi[k]!))
    iv.lo[k] = keyNonneg[k] ? Math.max(0, keyLo[k]! - slack) : keyLo[k]! - slack
    iv.hi[k] = keyHi[k]! + slack
    keyFinite.push(Math.abs(iv.lo[k]!) < HUGE && Math.abs(iv.hi[k]!) < HUGE)
  }
  bound(p, iv)
  const { lo, hi } = iv

  /** comfortably above zero over the box, beyond what reordered sums can move */
  const positive = (s: number) =>
    lo[s]! > SLACK * (Math.abs(lo[s]!) + Math.abs(hi[s]!))
  /** bounded over the box, and so over every block of a monotone op */
  const bounded = (s: number) =>
    Math.abs(lo[s]!) < HUGE && Math.abs(hi[s]!) < HUGE

  for (let k = 0; k < p.keys.length; k++) {
    nonneg[k] = keyNonneg[k] ? 1 : 0
    finite[k] = keyFinite[k] ? 1 : 0
  }
  for (const c of p.consts) {
    nonneg[c.slot] = c.value >= 0 ? 1 : 0
    finite[c.slot] = Math.abs(c.value) < HUGE ? 1 : 0
  }
  const all = (slots: readonly number[], of: Uint8Array) =>
    slots.every((s) => of[s] === 1)

  for (const op of p.ops) {
    const d = op.d
    switch (op.op) {
      case 'copy':
        nonneg[d] = nonneg[op.a]!
        finite[d] = finite[op.a]!
        break
      case 'fold': {
        const args = op.args
        const inputsFinite = all(args, finite)
        finite[d] = inputsFinite && bounded(d) ? 1 : 0
        if (op.f === 'max') {
          nonneg[d] = inputsFinite && args.some((s) => nonneg[s] === 1) ? 1 : 0
        } else {
          nonneg[d] = all(args, nonneg) ? 1 : 0
        }
        if (!nonneg[d] && finite[d] && positive(d)) {
          nonneg[d] = 1
        }
        break
      }
      case 'sum_frac':
        // in [0, 1] once x and c are non-negative and never both zero
        if (sumFracPlain(op.x, op.c, { nonneg, finite, lo, hi })) {
          nonneg[d] = 1
          finite[d] = 1
        }
        break
      case 'res':
        // positive and finite for any finite argument
        nonneg[d] = finite[op.a]!
        finite[d] = finite[op.a]!
        break
      case 'select': {
        const inputs = [op.x, op.y, op.pass, op.fail]
        finite[d] = all(inputs, finite) ? 1 : 0
        nonneg[d] = finite[d] && nonneg[op.pass] && nonneg[op.fail] ? 1 : 0
        break
      }
      case 'step':
        finite[d] = Math.abs(op.pass) < HUGE && Math.abs(op.fail) < HUGE ? 1 : 0
        nonneg[d] = op.pass >= 0 && op.fail >= 0 ? 1 : 0
        break
    }
  }
  return { nonneg, finite, lo, hi }
}

/**
 * Whether `sum_frac(x, c)` takes its rising branch in every block: both
 * non-negative and finite, and their sum kept above zero.
 */
export function sumFracPlain(x: number, c: number, facts: Facts): boolean {
  if (
    !facts.nonneg[x] ||
    !facts.nonneg[c] ||
    !facts.finite[x] ||
    !facts.finite[c]
  ) {
    return false
  }
  const sum = facts.lo[x]! + facts.lo[c]!
  return sum > SLACK * (Math.abs(facts.hi[x]!) + Math.abs(facts.hi[c]!))
}

/**
 * Whether a `mul` of `args` can skip its NaN checks: finite inputs whose running
 * product stays bounded, so no partial product overflows into `0 * inf`.
 */
export function mulPlain(args: readonly number[], facts: Facts): boolean {
  let magnitude = 1
  for (const s of args) {
    if (!facts.finite[s]) {
      return false
    }
    magnitude *= Math.max(Math.abs(facts.lo[s]!), Math.abs(facts.hi[s]!), 1)
  }
  return magnitude < HUGE
}
