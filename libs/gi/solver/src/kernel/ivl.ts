/**
 * Interval arithmetic over `LANES` blocks at once: lane `j` of `lo`/`hi` holds a
 * slot's range for block `j`. Same ops and same rules as `bounds.ts`, which is
 * the scalar form; this one amortizes the op dispatch over the lanes, which is
 * what makes bounding a queued row of the space affordable.
 *
 * The row stage is where this pays: a search queues millions of
 * (circlet, flower, plume-range) blocks and bounds 128 of them per pass.
 *
 * `run` uses the generated form from `codegen.ts`; `runInterpreted` is the
 * reference it is tested against.
 */
import { generatedFor, kernelOptions } from './codegen.js'
import { LANES, resFn } from './ops.js'
import type { Program } from './program.js'

const ANY_LO = Number.NEGATIVE_INFINITY
const ANY_HI = Number.POSITIVE_INFINITY

/** How far past a bound a value may sit before the block is dropped. */
const PAD_REL = 1e-9
const PAD_ABS = 1e-12

export class Ivl {
  readonly lo: Float64Array
  readonly hi: Float64Array

  constructor(p: Program) {
    this.lo = new Float64Array(p.slots * LANES)
    this.hi = new Float64Array(p.slots * LANES)
    for (const c of p.consts) {
      this.lo.fill(c.value, c.slot * LANES, (c.slot + 1) * LANES)
      this.hi.fill(c.value, c.slot * LANES, (c.slot + 1) * LANES)
    }
  }

  /**
   * Propagate every lane through the program; the key slots must be set first.
   * `pass` is a generated pass of `p` (`intervalsFor`), the generic one if left out.
   */
  run(p: Program, pass = generatedFor(p).intervals): void {
    if (kernelOptions.interpreted) {
      this.runInterpreted(p)
      return
    }
    pass(this.lo, this.hi)
  }

  /**
   * The reference implementation: the same rules, walked op by op. Kept for the
   * test that compares it with the generated pass, and for
   * `kernelOptions.interpreted`.
   */
  runInterpreted(p: Program): void {
    const lo = this.lo
    const hi = this.hi
    for (const op of p.ops) {
      const d = op.d * LANES
      switch (op.op) {
        case 'copy': {
          const a = op.a * LANES
          lo.copyWithin(d, a, a + LANES)
          hi.copyWithin(d, a, a + LANES)
          break
        }
        case 'fold': {
          const args = op.args
          const first = args[0]! * LANES
          lo.copyWithin(d, first, first + LANES)
          hi.copyWithin(d, first, first + LANES)
          switch (op.f) {
            case 'add': {
              for (let i = 1; i < args.length; i++) {
                const s = args[i]! * LANES
                for (let j = 0; j < LANES; j++) {
                  lo[d + j] += lo[s + j]!
                  hi[d + j] += hi[s + j]!
                }
              }
              break
            }
            case 'mul': {
              for (let i = 1; i < args.length; i++) {
                const s = args[i]! * LANES
                for (let j = 0; j < LANES; j++) {
                  const al = lo[d + j]!
                  const ah = hi[d + j]!
                  const bl = lo[s + j]!
                  const bh = hi[s + j]!
                  const p1 = al * bl
                  const p2 = al * bh
                  const p3 = ah * bl
                  const p4 = ah * bh
                  if (
                    Number.isNaN(p1) ||
                    Number.isNaN(p2) ||
                    Number.isNaN(p3) ||
                    Number.isNaN(p4)
                  ) {
                    lo[d + j] = ANY_LO
                    hi[d + j] = ANY_HI
                  } else {
                    lo[d + j] = Math.min(p1, p2, p3, p4)
                    hi[d + j] = Math.max(p1, p2, p3, p4)
                  }
                }
              }
              break
            }
            case 'min': {
              for (let i = 1; i < args.length; i++) {
                const s = args[i]! * LANES
                for (let j = 0; j < LANES; j++) {
                  lo[d + j] = Math.min(lo[d + j]!, lo[s + j]!)
                  hi[d + j] = Math.min(hi[d + j]!, hi[s + j]!)
                }
              }
              break
            }
            case 'max': {
              for (let i = 1; i < args.length; i++) {
                const s = args[i]! * LANES
                for (let j = 0; j < LANES; j++) {
                  lo[d + j] = Math.max(lo[d + j]!, lo[s + j]!)
                  hi[d + j] = Math.max(hi[d + j]!, hi[s + j]!)
                }
              }
              break
            }
          }
          break
        }
        case 'sum_frac': {
          // x / (x + c) rises with x and falls with c while both are >= 0
          const x = op.x * LANES
          const c = op.c * LANES
          for (let j = 0; j < LANES; j++) {
            const xl = lo[x + j]!
            const xh = hi[x + j]!
            const cl = lo[c + j]!
            const ch = hi[c + j]!
            if (xl >= 0 && cl >= 0 && xl + cl > 0) {
              const l = xl / (xl + ch)
              const h = xh / (xh + cl)
              const bad = Number.isNaN(l) || Number.isNaN(h)
              lo[d + j] = bad ? ANY_LO : l
              hi[d + j] = bad ? ANY_HI : h
            } else {
              lo[d + j] = ANY_LO
              hi[d + j] = ANY_HI
            }
          }
          break
        }
        case 'res': {
          // res is continuous and decreasing
          const a = op.a * LANES
          for (let j = 0; j < LANES; j++) {
            lo[d + j] = resFn(hi[a + j]!)
            hi[d + j] = resFn(lo[a + j]!)
          }
          break
        }
        case 'select': {
          const x = op.x * LANES
          const y = op.y * LANES
          const pass = op.pass * LANES
          const fail = op.fail * LANES
          for (let j = 0; j < LANES; j++) {
            const always = lo[x + j]! >= hi[y + j]!
            const never = hi[x + j]! < lo[y + j]!
            lo[d + j] = always
              ? lo[pass + j]!
              : never
                ? lo[fail + j]!
                : Math.min(lo[pass + j]!, lo[fail + j]!)
            hi[d + j] = always
              ? hi[pass + j]!
              : never
                ? hi[fail + j]!
                : Math.max(hi[pass + j]!, hi[fail + j]!)
          }
          break
        }
        case 'step': {
          const x = op.x * LANES
          const lowBranch = Math.min(op.pass, op.fail)
          const highBranch = Math.max(op.pass, op.fail)
          for (let j = 0; j < LANES; j++) {
            const always = lo[x + j]! >= op.y
            const never = hi[x + j]! < op.y
            lo[d + j] = always ? op.pass : never ? op.fail : lowBranch
            hi[d + j] = always ? op.pass : never ? op.fail : highBranch
          }
          break
        }
      }
      // a NaN in either end of a lane's range is no range at all
      for (let j = 0; j < LANES; j++) {
        if (Number.isNaN(lo[d + j]!) || Number.isNaN(hi[d + j]!)) {
          lo[d + j] = ANY_LO
          hi[d + j] = ANY_HI
        }
      }
    }
  }
}

/** The padded upper bound of a slot, as the search compares it. */
function upper(hi: number): number {
  return hi + Math.abs(hi) * PAD_REL + PAD_ABS
}

/** True when lane `j` cannot reach `floor` or cannot meet a constraint. */
export function hopelessLane(
  p: Program,
  ivl: Ivl,
  lane: number,
  floor: number
): boolean {
  if (upper(ivl.hi[p.objective * LANES + lane]!) < floor) {
    return true
  }
  for (const c of p.constraints) {
    if (upper(ivl.hi[c.slot * LANES + lane]!) < c.min) {
      return true
    }
  }
  return false
}
