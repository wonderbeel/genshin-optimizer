/**
 * Lane registers: one value per build per slot, `LANES` builds at a time.
 *
 * The op loops are the plain-JS form of the kernel's hot path. V8 does not
 * vectorize them (there is no SIMD in the language), so the batching pays for
 * its dispatch once per op rather than once per build, and the loops stay tight
 * enough to keep their bounds checks predictable.
 */
import { generatedFor, kernelOptions } from './codegen.js'
import { LANES, resFn } from './ops.js'
import type { Program } from './program.js'

/** A thread's register file: `slots` slots of `LANES` values, rows of artifacts. */
export class Lanes {
  readonly data: Float64Array

  constructor(p: Program) {
    this.data = new Float64Array(p.slots * LANES)
    for (const c of p.consts) {
      this.data.fill(c.value, c.slot * LANES, (c.slot + 1) * LANES)
    }
  }

  /** Evaluate every op over the whole batch, with this program's generated pass. */
  eval(p: Program): void {
    if (kernelOptions.interpreted) {
      evalInterpreted(p, this.data)
      return
    }
    generatedFor(p).lanes(this.data)
  }
}

/**
 * The reference evaluator: the same arithmetic, walked op by op. Kept for the
 * test that compares it with the generated pass, and for `kernelOptions.interpreted`.
 */
export function evalInterpreted(p: Program, v: Float64Array): void {
  for (const op of p.ops) {
    switch (op.op) {
      case 'copy': {
        v.copyWithin(op.d * LANES, op.a * LANES, (op.a + 1) * LANES)
        break
      }
      case 'fold': {
        const d = op.d * LANES
        const first = op.args[0]! * LANES
        for (let j = 0; j < LANES; j++) {
          v[d + j] = v[first + j]
        }
        switch (op.f) {
          case 'add': {
            for (let i = 1; i < op.args.length; i++) {
              const s = op.args[i]! * LANES
              for (let j = 0; j < LANES; j++) {
                v[d + j] += v[s + j]
              }
            }
            break
          }
          case 'mul': {
            for (let i = 1; i < op.args.length; i++) {
              const s = op.args[i]! * LANES
              for (let j = 0; j < LANES; j++) {
                v[d + j] *= v[s + j]
              }
            }
            break
          }
          case 'min': {
            for (let i = 1; i < op.args.length; i++) {
              const s = op.args[i]! * LANES
              for (let j = 0; j < LANES; j++) {
                const x = v[s + j]!
                if (x < v[d + j]!) {
                  v[d + j] = x
                }
              }
            }
            break
          }
          case 'max': {
            for (let i = 1; i < op.args.length; i++) {
              const s = op.args[i]! * LANES
              for (let j = 0; j < LANES; j++) {
                const x = v[s + j]!
                if (x > v[d + j]!) {
                  v[d + j] = x
                }
              }
            }
            break
          }
        }
        break
      }
      case 'sum_frac': {
        const d = op.d * LANES
        const x = op.x * LANES
        const c = op.c * LANES
        for (let j = 0; j < LANES; j++) {
          v[d + j] = v[x + j]! / (v[x + j]! + v[c + j]!)
        }
        break
      }
      case 'res': {
        const d = op.d * LANES
        const a = op.a * LANES
        for (let j = 0; j < LANES; j++) {
          v[d + j] = resFn(v[a + j]!)
        }
        break
      }
      case 'select': {
        const d = op.d * LANES
        const x = op.x * LANES
        const y = op.y * LANES
        const pass = op.pass * LANES
        const fail = op.fail * LANES
        for (let j = 0; j < LANES; j++) {
          v[d + j] = v[x + j]! >= v[y + j]! ? v[pass + j]! : v[fail + j]!
        }
        break
      }
      case 'step': {
        const d = op.d * LANES
        const x = op.x * LANES
        for (let j = 0; j < LANES; j++) {
          v[d + j] = v[x + j]! >= op.y ? op.pass : op.fail
        }
        break
      }
    }
  }
}
