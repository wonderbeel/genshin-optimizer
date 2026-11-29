/**
 * Lane registers: one value per build per slot, `LANES` builds at a time.
 * Batching pays the per-op dispatch once per `LANES` builds instead of once per
 * build.
 */
import { generatedFor } from './codegen.js'
import { LANES, resFn } from './ops.js'
import type { Program } from './program.js'

/** A register file: `slots` slots of `LANES` values, slot `s` at `s * LANES`. */
export class Lanes {
  readonly data: Float64Array

  constructor(p: Program) {
    this.data = new Float64Array(p.slots * LANES)
    for (const c of p.consts) {
      this.data.fill(c.value, c.slot * LANES, (c.slot + 1) * LANES)
    }
  }

  /** Evaluate every op over the whole batch with the program's generated pass. */
  eval(p: Program): void {
    generatedFor(p).lanes(this.data)
  }
}

/**
 * The reference evaluator, walked op by op. `codegen.test.ts` holds the
 * generated pass to it.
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
