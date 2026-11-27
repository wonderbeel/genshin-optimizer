/**
 * Interval arithmetic over the same lowered ops as `evaluate.ts`: given a range
 * per dyn key, every slot ends up holding a range that contains its value for
 * any build whose stat sums lie inside the ranges of its keys.
 *
 * Used to skip whole blocks of the search space: if the objective's upper bound
 * cannot reach the top-N floor, or a constrained root's upper bound cannot reach
 * its minimum, no build in the block can be in the answer. This is what
 * `computeNodeRange` computes in `common.ts`, over `OptNode` directly; the
 * version here reads the lowered program instead.
 */

import { generatedFor, kernelOptions } from './codegen.js'
import { resFn } from './ops.js'
import type { Program } from './program.js'

/** One range per slot, reuse one `Interval` per search rather than per block. */
export type Interval = { lo: Float64Array; hi: Float64Array }

const ANY_LO = Number.NEGATIVE_INFINITY
const ANY_HI = Number.POSITIVE_INFINITY

/**
 * How far past a bound a value may sit before the build is dropped: two f64 sums
 * of the same terms can differ by a few ulps (~1e-15 relative), and the bound is
 * what decides whether a block is enumerated at all.
 */
const PAD_REL = 1e-9
const PAD_ABS = 1e-12

export function makeInterval(p: Program): Interval {
  const lo = new Float64Array(p.slots).fill(-0)
  const hi = new Float64Array(p.slots).fill(-0)
  for (const c of p.consts) {
    lo[c.slot] = c.value
    hi[c.slot] = c.value
  }
  return { lo, hi }
}

/** Number; NaN means the range is not known, which makes it unbounded. */
function isUnknown(a: number, b: number): boolean {
  return Number.isNaN(a) || Number.isNaN(b)
}

/**
 * Propagate `iv` through every op in program order. The dyn key slots must hold
 * the range of the stat sums for the block being bounded.
 */
export function bound(p: Program, iv: Interval): void {
  if (kernelOptions.interpreted) {
    boundInterpreted(p, iv)
    return
  }
  generatedFor(p).scalar(iv.lo, iv.hi)
}

/**
 * The reference implementation: the same rules, walked op by op. Kept for the
 * test that compares it with the generated pass, and for `kernelOptions.interpreted`.
 */
export function boundInterpreted(p: Program, iv: Interval): void {
  const { lo, hi } = iv
  for (const op of p.ops) {
    switch (op.op) {
      case 'copy': {
        lo[op.d] = lo[op.a]!
        hi[op.d] = hi[op.a]!
        break
      }
      case 'fold': {
        const args = op.args
        switch (op.f) {
          case 'add': {
            let l = lo[args[0]!]!
            let h = hi[args[0]!]!
            for (let i = 1; i < args.length; i++) {
              l += lo[args[i]!]!
              h += hi[args[i]!]!
            }
            lo[op.d] = l
            hi[op.d] = h
            break
          }
          case 'mul': {
            let l = lo[args[0]!]!
            let h = hi[args[0]!]!
            for (let i = 1; i < args.length; i++) {
              const c = lo[args[i]!]!
              const d = hi[args[i]!]!
              const p1 = l * c
              const p2 = l * d
              const p3 = h * c
              const p4 = h * d
              if (isUnknown(p1, p4) || isUnknown(p2, p3)) {
                l = ANY_LO
                h = ANY_HI
              } else {
                l = Math.min(p1, p2, p3, p4)
                h = Math.max(p1, p2, p3, p4)
              }
            }
            lo[op.d] = l
            hi[op.d] = h
            break
          }
          case 'min': {
            let l = lo[args[0]!]!
            let h = hi[args[0]!]!
            for (let i = 1; i < args.length; i++) {
              l = Math.min(l, lo[args[i]!]!)
              h = Math.min(h, hi[args[i]!]!)
            }
            lo[op.d] = l
            hi[op.d] = h
            break
          }
          case 'max': {
            let l = lo[args[0]!]!
            let h = hi[args[0]!]!
            for (let i = 1; i < args.length; i++) {
              l = Math.max(l, lo[args[i]!]!)
              h = Math.max(h, hi[args[i]!]!)
            }
            lo[op.d] = l
            hi[op.d] = h
            break
          }
        }
        break
      }
      case 'sum_frac': {
        // x / (x + c) rises with x and falls with c while both are >= 0
        const xl = lo[op.x]!
        const xh = hi[op.x]!
        const cl = lo[op.c]!
        const ch = hi[op.c]!
        if (xl >= 0 && cl >= 0 && xl + cl > 0) {
          lo[op.d] = xl / (xl + ch)
          hi[op.d] = xh / (xh + cl)
          if (isUnknown(lo[op.d]!, hi[op.d]!)) {
            lo[op.d] = ANY_LO
            hi[op.d] = ANY_HI
          }
        } else {
          lo[op.d] = ANY_LO
          hi[op.d] = ANY_HI
        }
        break
      }
      case 'res': {
        // res is continuous and decreasing
        lo[op.d] = resFn(hi[op.a]!)
        hi[op.d] = resFn(lo[op.a]!)
        break
      }
      case 'select': {
        const xl = lo[op.x]!
        const xh = hi[op.x]!
        const yl = lo[op.y]!
        const yh = hi[op.y]!
        if (xl >= yh) {
          lo[op.d] = lo[op.pass]!
          hi[op.d] = hi[op.pass]!
        } else if (xh < yl) {
          lo[op.d] = lo[op.fail]!
          hi[op.d] = hi[op.fail]!
        } else {
          lo[op.d] = Math.min(lo[op.pass]!, lo[op.fail]!)
          hi[op.d] = Math.max(hi[op.pass]!, hi[op.fail]!)
        }
        break
      }
      case 'step': {
        const xl = lo[op.x]!
        const xh = hi[op.x]!
        if (xl >= op.y) {
          lo[op.d] = op.pass
          hi[op.d] = op.pass
        } else if (xh < op.y) {
          lo[op.d] = op.fail
          hi[op.d] = op.fail
        } else {
          lo[op.d] = Math.min(op.pass, op.fail)
          hi[op.d] = Math.max(op.pass, op.fail)
        }
        break
      }
    }
    // a NaN anywhere in a slot's range is no range at all
    if (isUnknown(lo[op.d]!, hi[op.d]!)) {
      lo[op.d] = ANY_LO
      hi[op.d] = ANY_HI
    }
  }
}

/** The padded upper bound of a slot, as the search compares it. */
function upper(hi: number): number {
  return hi + Math.abs(hi) * PAD_REL + PAD_ABS
}

/**
 * True when no build in the ranges `iv` can reach `floor` or meet every
 * constraint, so the whole block can be skipped.
 */
export function hopeless(p: Program, iv: Interval, floor: number): boolean {
  if (upper(iv.hi[p.objective]!) < floor) {
    return true
  }
  for (const c of p.constraints) {
    if (upper(iv.hi[c.slot]!) < c.min) {
      return true
    }
  }
  return false
}

/**
 * Copy a set of per-key ranges into the key slots of `iv`.
 *
 * A plain loop, not `set(lo.subarray(...))`: this runs once per block, per
 * circlet run and per circlet piece, and two `subarray` views cost more than
 * the copy itself (54 ns a call against ~10 ns for the loop over a dozen keys).
 */
export function setKeyRange(
  p: Program,
  iv: Interval,
  lo: Float64Array,
  hi: Float64Array
): void {
  const keys = p.keys.length
  for (let k = 0; k < keys; k++) {
    iv.lo[k] = lo[k]!
    iv.hi[k] = hi[k]!
  }
}
