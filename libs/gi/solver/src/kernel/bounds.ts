/**
 * Interval arithmetic over the lowered ops of `evaluate.ts`: given a range per
 * dyn key, every slot gets a range that contains its value for any build whose
 * stat sums lie inside those key ranges.
 *
 * The search skips a block of builds when the objective's upper bound cannot
 * reach the top-N floor, or a constraint's upper bound cannot reach its
 * minimum. `computeNodeRange` in `common.ts` does the same over `OptNode`; this
 * version reads the lowered program.
 */

import { generatedFor } from './codegen.js'
import { ANY_HI, ANY_LO, resFn, upper } from './ops.js'
import type { Program } from './program.js'

/** One range per slot. Allocate one per search and refill it per block. */
export type Interval = { lo: Float64Array; hi: Float64Array }

export function makeInterval(p: Program): Interval {
  const lo = new Float64Array(p.slots).fill(-0)
  const hi = new Float64Array(p.slots).fill(-0)
  for (const c of p.consts) {
    lo[c.slot] = c.value
    hi[c.slot] = c.value
  }
  return { lo, hi }
}

/** A NaN end means the range is unknown, so it becomes unbounded. */
function isUnknown(a: number, b: number): boolean {
  return Number.isNaN(a) || Number.isNaN(b)
}

/**
 * Propagate `iv` through every op in program order. The dyn key slots must hold
 * the range of the stat sums for the block being bounded.
 */
export function bound(p: Program, iv: Interval): void {
  generatedFor(p).scalar(iv.lo, iv.hi)
}

/**
 * The reference implementation, walked op by op. `codegen.test.ts` holds the
 * generated pass to it.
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
    // a NaN at either end makes the slot's range unbounded
    if (isUnknown(lo[op.d]!, hi[op.d]!)) {
      lo[op.d] = ANY_LO
      hi[op.d] = ANY_HI
    }
  }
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
