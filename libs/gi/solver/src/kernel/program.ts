/**
 * Lowers the optimized formula graph to a flat list of ops over numbered slots,
 * which the kernel's passes run over `LANES` builds at a time.
 *
 * The nodes have already been through `optimize()` (constant folding, n-ary
 * `add`/`mul`, shared subtrees), so lowering only numbers the nodes and assigns
 * slots, much like `precompute` does for its evaluator.
 */
import type { OptNode } from '@genshin-optimizer/gi/wr'
import { forEachNodes } from '@genshin-optimizer/gi/wr'

type Fold = 'add' | 'mul' | 'min' | 'max'

type Op =
  | { op: 'copy'; d: number; a: number }
  | { op: 'fold'; f: Fold; d: number; args: readonly number[] }
  | { op: 'sum_frac'; d: number; x: number; c: number }
  | { op: 'res'; d: number; a: number }
  /** `d = x >= y ? pass : fail` over whole slots */
  | {
      op: 'select'
      d: number
      x: number
      y: number
      pass: number
      fail: number
    }
  /** `select` whose threshold and branches are constants (stat thresholds) */
  | { op: 'step'; d: number; x: number; y: number; pass: number; fail: number }

/**
 * The lowered graph. Slots `0..keys.length` hold the per-key stat sums (the only
 * way a build enters the graph), then one slot per distinct `const`, then one
 * per node. Slots are never reused, so an op may read a slot while it writes
 * another and the lane loops need no staging.
 */
export type Program = {
  /** the dyn keys the nodes read; slot `k` holds key `k`'s sum over base stats and the five pieces */
  keys: string[]
  /** constant slots, filled once per register file */
  consts: { slot: number; value: number }[]
  ops: Op[]
  slots: number
  /** value slot of the optimization target, the last of the compiled `nodes` */
  objective: number
  /** (slot, minimum) for every constrained root */
  constraints: { slot: number; min: number }[]
}

/**
 * `nodes` (`[...constraints, objective]`, as `ComputeWorker` holds them)
 * lowered to a `Program`. `minimum` marks which roots are constrained and must
 * line up with `nodes`; a non-finite minimum means "unconstrained".
 */
export function compileProgram(
  nodes: readonly OptNode[],
  minimum: readonly number[]
): Program {
  const order: OptNode[] = []
  forEachNodes(
    nodes as OptNode[],
    () => {},
    (f) => order.push(f)
  )

  /** value slot of a dyn key (stat sum), one per distinct key */
  const keySlot = new Map<string, number>()
  const keys: string[] = []
  // number the keys before any other slot, so slot k is key k's stat sum
  for (const f of order) {
    if (f.operation !== 'read') {
      continue
    }
    const key = String(f.path[1])
    if (!keySlot.has(key)) {
      keySlot.set(key, keys.length)
      keys.push(key)
    }
  }

  /** value slot of a constant, shared by equal values */
  const constSlot = new Map<number, number>()
  const consts: { slot: number; value: number }[] = []
  const ops: Op[] = []
  const slotOf = new Map<OptNode, number>()
  let slots = keys.length

  const newSlot = () => slots++
  const constFor = (value: number): number => {
    let slot = constSlot.get(value)
    if (slot === undefined) {
      slot = newSlot()
      constSlot.set(value, slot)
      consts.push({ slot, value })
    }
    return slot
  }
  /** an operand's constant value, or undefined when it is not a const */
  const constOperand = (x: unknown): number | undefined => {
    const node = x as OptNode
    return node.operation === 'const' ? Number(node.value) : undefined
  }

  for (const f of order) {
    const args = f.operands.map((x) => slotOf.get(x as OptNode)!)
    switch (f.operation) {
      case 'read': {
        const key = String(f.path[1])
        slotOf.set(f, keySlot.get(key)!)
        break
      }
      case 'const': {
        slotOf.set(f, constFor(Number(f.value)))
        break
      }
      case 'add':
      case 'mul':
      case 'min':
      case 'max': {
        const d = newSlot()
        if (args.length === 0) {
          const identity =
            f.operation === 'mul'
              ? 1
              : f.operation === 'min'
                ? Number.POSITIVE_INFINITY
                : f.operation === 'max'
                  ? Number.NEGATIVE_INFINITY
                  : 0
          ops.push({
            op: 'copy',
            d,
            a: constFor(identity),
          })
        } else if (args.length === 1) {
          ops.push({ op: 'copy', d, a: args[0]! })
        } else {
          ops.push({ op: 'fold', f: f.operation, d, args })
        }
        slotOf.set(f, d)
        break
      }
      case 'sum_frac': {
        const d = newSlot()
        ops.push({ op: 'sum_frac', d, x: args[0]!, c: args[1]! })
        slotOf.set(f, d)
        break
      }
      case 'res': {
        const d = newSlot()
        ops.push({ op: 'res', d, a: args[0]! })
        slotOf.set(f, d)
        break
      }
      case 'threshold': {
        const d = newSlot()
        const threshold = constOperand(f.operands[1])
        const pass = constOperand(f.operands[2])
        const fail = constOperand(f.operands[3])
        if (
          threshold !== undefined &&
          pass !== undefined &&
          fail !== undefined
        ) {
          ops.push({ op: 'step', d, x: args[0]!, y: threshold, pass, fail })
        } else {
          ops.push({
            op: 'select',
            d,
            x: args[0]!,
            y: args[1]!,
            pass: args[2]!,
            fail: args[3]!,
          })
        }
        slotOf.set(f, d)
        break
      }
      default:
        throw new Error(
          `kernel: unsupported node operation "${(f as { operation: string }).operation}"`
        )
    }
  }

  const roots = nodes.map((f) => slotOf.get(f as OptNode)!)
  // every root but the objective (the last one) may carry a minimum
  const constraints = minimum.flatMap((min, i) =>
    i === roots.length - 1 || !Number.isFinite(min)
      ? []
      : [{ slot: roots[i]!, min }]
  )
  return {
    keys,
    consts,
    ops,
    slots,
    objective: roots[roots.length - 1]!,
    constraints,
  }
}
