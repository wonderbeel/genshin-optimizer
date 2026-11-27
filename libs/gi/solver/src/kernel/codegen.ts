/**
 * The two passes that pay as generated straight-line code: one `Function` per
 * `Program`, built the way `precompute` in `libs/gi/wr` builds its evaluator.
 *
 * Each pass exists twice. The interpreted ones (`bounds.ts`, `evaluate.ts`) walk
 * `Program.ops` and pay a dispatch, a `switch` and a handful of property loads
 * per op. The generated ones pay that once, here, and then run one statement per
 * op (the scalar bound) or one lane loop per op (the evaluator), with the slot
 * offsets folded into the source and every fold chained instead of looping over
 * its operands.
 *
 * The arithmetic is not re-derived here: every branch matches the interpreted
 * pass statement for statement, including the rules the graph does not state:
 * a NaN end of a range makes it unbounded, `mul` takes the min and max of the
 * four products, `sum_frac` is only monotone while both operands are >= 0, and
 * `min`/`max` of values compare instead of calling `Math.min`, which would turn
 * a NaN operand into a NaN result where the interpreted pass keeps the other
 * operand. `codegen.test.ts` holds the two implementations to each other.
 *
 * `Ivl.run()` (`ivl.ts`) is generated too, with one loop per op: the
 * interpreted pass walks every lane once for the op and once more to turn a NaN
 * end into an unbounded range, and that second walk is only needed where a NaN
 * can appear. The generated passes are cached by their source, so the program
 * each filter lowers from the same graph reuses a `Function` the JIT has
 * already optimized.
 */
import { assertUnreachable } from '@genshin-optimizer/common/util'
import { LANES, resFn } from './ops.js'
import type { Program } from './program.js'

type Op = Program['ops'][number]

/** A range no value can leave; what a NaN end of a range becomes. */
const ANY_LO = '-Infinity'
const ANY_HI = 'Infinity'

/**
 * The generated passes of one program, each named after the interpreted one it
 * replaces: `bound()` and `Lanes.eval()`.
 */
export type Generated = {
  /** `bound()` of `bounds.ts`: a range per slot, one interval at a time. */
  scalar: (lo: Float64Array, hi: Float64Array) => void
  /** `Lanes.eval()` of `evaluate.ts`: a value per slot over `LANES` builds. */
  lanes: (v: Float64Array) => void
  /** `Ivl.run()` of `ivl.ts`: a range per slot over `LANES` blocks. */
  intervals: (lo: Float64Array, hi: Float64Array) => void
}

/** One generated pass set per program; `prepareKernel` compiles one per solve. */
const GENERATED = new WeakMap<Program, Generated>()

/**
 * The program last asked for. A solve uses one program for its whole life and
 * the scalar bound runs once per block and once per circlet row, so this keeps
 * the WeakMap probe off the hot path.
 */
let recent: { p: Program; generated: Generated } | undefined

/**
 * `interpreted` runs the reference passes instead of the generated ones, so both
 * can be timed on the same problem.
 */
export const kernelOptions = { interpreted: false }

/**
 * The passes of `p`, generated on first use, in the worker that solves with it.
 */
export function generatedFor(p: Program): Generated {
  if (recent !== undefined && recent.p === p) {
    return recent.generated
  }
  let generated = GENERATED.get(p)
  if (generated === undefined) {
    generated = generate(p)
    GENERATED.set(p, generated)
  }
  recent = { p, generated }
  return generated
}

/** Passes already compiled in this worker, by their source. */
const BY_SOURCE = new Map<string, unknown>()

function cached(name: string, params: string, body: string): unknown {
  const key = `${name}(${params})\n${body}`
  let fn = BY_SOURCE.get(key)
  if (fn === undefined) {
    fn = compile(name, params, body)
    BY_SOURCE.set(key, fn)
  }
  return fn
}

/**
 * Ops per generated function. V8 only optimizes a function fully while its
 * bytecode stays under a size limit (`--max-optimized-bytecode-size`), and one
 * function for a whole large graph went over it: on a 229-node graph the interval
 * pass stopped at the mid tier and the solve took 4x longer (81 s against 18 s
 * once split; 8 to 48 ops per chunk all measured the same).
 */
const OPS_PER_CHUNK = 24

/**
 * A pass as functions of at most `OPS_PER_CHUNK` ops each, called in order by a
 * generated wrapper with one call site per chunk, so every call stays
 * monomorphic.
 */
function chunked(name: string, params: string, ops: string[][]): unknown {
  const parts: unknown[] = []
  for (let i = 0; i < ops.length; i += OPS_PER_CHUNK) {
    const body = ops
      .slice(i, i + OPS_PER_CHUNK)
      .flat()
      .join('\n')
    parts.push(cached(`${name}${parts.length}`, params, body))
  }
  if (parts.length === 1) {
    return parts[0]
  }
  const names = parts.map((_, i) => `f${i}`)
  const calls = names.map((f) => `  ${f}(${params})`).join('\n')
  const factory = new Function(
    ...names,
    `"use strict";\nreturn function ${name}(${params}) {\n${calls}\n}`
  )
  return factory(...parts)
}

/** Build the passes of `p`: the source of each op, then the functions. */
function generate(p: Program): Generated {
  return {
    scalar: chunked(
      'scalarBound',
      'lo, hi',
      scalarOps(p)
    ) as Generated['scalar'],
    lanes: chunked('laneEval', 'v', laneOps(p)) as Generated['lanes'],
    intervals: chunked(
      'intervals',
      'lo, hi',
      intervalOps(p)
    ) as Generated['intervals'],
  }
}

/**
 * `body` as a function of `params`, with `LANES` and `res` in scope so the body
 * reads like the interpreted pass it mirrors (and like `precompute`'s).
 */
function compile(name: string, params: string, body: string): unknown {
  const indented = body
    .split('\n')
    .map((line) => (line === '' ? line : `  ${line}`))
    .join('\n')
  const factory = new Function(
    'LANES',
    'res',
    `"use strict";\nreturn function ${name}(${params}) {\n${indented}\n}`
  )
  return factory(LANES, resFn)
}

/** The scalar bound: one statement per op, over the whole interval. */
function scalarOps(p: Program): string[][] {
  return p.ops.map((op) => [`// ${describe(op)}`, ...scalarStatements(op)])
}

/** The lane evaluator: one lane loop per op over the value buffer. */
function laneOps(p: Program): string[][] {
  return p.ops.map((op) => [`// ${describe(op)}`, ...valueStatements(op)])
}

/**
 * The interval pass over `LANES` blocks: one lane loop per op. `maybeNaN` marks
 * the slots whose range may hold a NaN end: the key slots, which the caller fills,
 * and NaN constants. Every op's own output is never NaN once written, so an op
 * only checks for NaN when it can make one (`add` of two infinities) or when it
 * reads a slot that may hold one; `mul` and `sum_frac` handle it in the op.
 */
function intervalOps(p: Program): string[][] {
  const maybeNaN = new Set<number>()
  for (let k = 0; k < p.keys.length; k++) {
    maybeNaN.add(k)
  }
  for (const c of p.consts) {
    if (Number.isNaN(c.value)) {
      maybeNaN.add(c.slot)
    }
  }
  return p.ops.map((op) => [
    `// ${describe(op)}`,
    ...intervalStatements(op, maybeNaN),
  ])
}

/** Slots an op reads. */
function inputs(op: Op): number[] {
  switch (op.op) {
    case 'copy':
    case 'res':
      return [op.a]
    case 'fold':
      return [...op.args]
    case 'sum_frac':
      return [op.x, op.c]
    case 'select':
      return [op.x, op.y, op.pass, op.fail]
    case 'step':
      return [op.x]
  }
}

/** One op of the interval pass, at every lane. */
function intervalStatements(op: Op, maybeNaN: ReadonlySet<number>): string[] {
  const lo = (slot: number) => `lo[${slot * LANES} + j]`
  const hi = (slot: number) => `hi[${slot * LANES} + j]`
  const d = op.d * LANES
  const reads = inputs(op).some((s) => maybeNaN.has(s))
  /** store `l`/`h`, unbounded if either is NaN when `check` */
  const store = (check: boolean) =>
    check
      ? [
          'if (l !== l || h !== h) {',
          `  lo[${d} + j] = ${ANY_LO}`,
          `  hi[${d} + j] = ${ANY_HI}`,
          '} else {',
          `  lo[${d} + j] = l`,
          `  hi[${d} + j] = h`,
          '}',
        ]
      : [`lo[${d} + j] = l`, `hi[${d} + j] = h`]
  const loop = (body: string[]) => [
    'for (let j = 0; j < LANES; j++) {',
    ...body.map(indent),
    '}',
  ]
  switch (op.op) {
    case 'copy': {
      if (!reads) {
        const a = op.a * LANES
        return [
          `lo.copyWithin(${d}, ${a}, ${a + LANES})`,
          `hi.copyWithin(${d}, ${a}, ${a + LANES})`,
        ]
      }
      return loop([
        `const l = ${lo(op.a)}`,
        `const h = ${hi(op.a)}`,
        ...store(true),
      ])
    }
    case 'fold': {
      const args = op.args
      switch (op.f) {
        case 'add':
          // the same left-to-right sum; two infinities can make a NaN here
          return loop([
            `const l = ${args.map(lo).join(' + ')}`,
            `const h = ${args.map(hi).join(' + ')}`,
            ...store(true),
          ])
        case 'mul': {
          const [first, ...rest] = args
          const body = [`let l = ${lo(first!)}`, `let h = ${hi(first!)}`]
          for (const arg of rest) {
            body.push(
              '{',
              `  const cl = ${lo(arg)}`,
              `  const ch = ${hi(arg)}`,
              '  const ll = l * cl',
              '  const lh = l * ch',
              '  const hl = h * cl',
              '  const hh = h * ch',
              '  if (ll !== ll || lh !== lh || hl !== hl || hh !== hh) {',
              `    l = ${ANY_LO}`,
              `    h = ${ANY_HI}`,
              '  } else {',
              '    l = Math.min(ll, lh, hl, hh)',
              '    h = Math.max(ll, lh, hl, hh)',
              '  }',
              '}'
            )
          }
          return loop([...body, ...store(false)])
        }
        case 'min':
        case 'max': {
          const pick = op.f === 'min' ? 'Math.min' : 'Math.max'
          return loop([
            `const l = ${pick}(${args.map(lo).join(', ')})`,
            `const h = ${pick}(${args.map(hi).join(', ')})`,
            ...store(reads),
          ])
        }
      }
      break
    }
    case 'sum_frac':
      // x / (x + c) rises with x and falls with c while both are >= 0
      return loop([
        `const xl = ${lo(op.x)}`,
        `const xh = ${hi(op.x)}`,
        `const cl = ${lo(op.c)}`,
        `const ch = ${hi(op.c)}`,
        `let l = ${ANY_LO}`,
        `let h = ${ANY_HI}`,
        'if (xl >= 0 && cl >= 0 && xl + cl > 0) {',
        '  l = xl / (xl + ch)',
        '  h = xh / (xh + cl)',
        '}',
        ...store(true),
      ])
    case 'res':
      // res is continuous and decreasing, so the ends swap
      return loop([
        `const l = res(${hi(op.a)})`,
        `const h = res(${lo(op.a)})`,
        ...store(reads),
      ])
    case 'select':
      return loop([
        `const always = ${lo(op.x)} >= ${hi(op.y)}`,
        `const never = ${hi(op.x)} < ${lo(op.y)}`,
        `const l = always ? ${lo(op.pass)} : never ? ${lo(op.fail)} : Math.min(${lo(op.pass)}, ${lo(op.fail)})`,
        `const h = always ? ${hi(op.pass)} : never ? ${hi(op.fail)} : Math.max(${hi(op.pass)}, ${hi(op.fail)})`,
        ...store(reads),
      ])
    case 'step': {
      const nan = Number.isNaN(op.pass) || Number.isNaN(op.fail)
      return loop([
        `const always = ${lo(op.x)} >= ${num(op.y)}`,
        `const never = ${hi(op.x)} < ${num(op.y)}`,
        `const l = always ? ${num(op.pass)} : never ? ${num(op.fail)} : ${num(Math.min(op.pass, op.fail))}`,
        `const h = always ? ${num(op.pass)} : never ? ${num(op.fail)} : ${num(Math.max(op.pass, op.fail))}`,
        ...store(nan),
      ])
    }
  }
  throw new Error(`kernel: no interval statements for ${describe(op)}`)
}

/** The op in the lowered graph's terms, as the comment above its statements. */
function describe(op: Op): string {
  switch (op.op) {
    case 'copy':
      return `s${op.d} = s${op.a}`
    case 'fold':
      return `s${op.d} = ${op.f}(${op.args.map((a) => `s${a}`).join(', ')})`
    case 'sum_frac':
      return `s${op.d} = sum_frac(s${op.x}, s${op.c})`
    case 'res':
      return `s${op.d} = res(s${op.a})`
    case 'select':
      return `s${op.d} = s${op.x} >= s${op.y} ? s${op.pass} : s${op.fail}`
    case 'step':
      return `s${op.d} = s${op.x} >= ${num(op.y)} ? ${num(op.pass)} : ${num(op.fail)}`
  }
}

/**
 * One op of the scalar bound: the statements that write `op.d`, then the guard
 * that turns a NaN end of the new range into an unbounded one.
 */
function scalarStatements(op: Op): string[] {
  const lo = (slot: number) => `lo[${slot}]`
  const hi = (slot: number) => `hi[${slot}]`
  /** a NaN anywhere in the new range is no range at all */
  const guard = [
    `if (Number.isNaN(${lo(op.d)}) || Number.isNaN(${hi(op.d)})) {`,
    `  ${lo(op.d)} = ${ANY_LO}`,
    `  ${hi(op.d)} = ${ANY_HI}`,
    '}',
  ]
  switch (op.op) {
    case 'copy':
      return [
        `${lo(op.d)} = ${lo(op.a)}`,
        `${hi(op.d)} = ${hi(op.a)}`,
        ...guard,
      ]
    case 'fold': {
      const args = op.args
      switch (op.f) {
        case 'add':
          // the same left-to-right sum the interpreted pass accumulates
          return [
            `${lo(op.d)} = ${args.map(lo).join(' + ')}`,
            `${hi(op.d)} = ${args.map(hi).join(' + ')}`,
            ...guard,
          ]
        case 'mul': {
          // the range is the min and max of the four products per operand
          const [first, ...rest] = args
          const lines = [
            '{',
            `  let l = ${lo(first!)}`,
            `  let h = ${hi(first!)}`,
          ]
          for (const arg of rest) {
            lines.push(
              '  {',
              `    const cl = ${lo(arg)}`,
              `    const ch = ${hi(arg)}`,
              '    const ll = l * cl',
              '    const lh = l * ch',
              '    const hl = h * cl',
              '    const hh = h * ch',
              '    const bad =',
              '      Number.isNaN(ll) || Number.isNaN(lh) || Number.isNaN(hl) || Number.isNaN(hh)',
              '    if (bad) {',
              `      l = ${ANY_LO}`,
              `      h = ${ANY_HI}`,
              '    } else {',
              '      l = Math.min(ll, lh, hl, hh)',
              '      h = Math.max(ll, lh, hl, hh)',
              '    }',
              '  }'
            )
          }
          lines.push(`  ${lo(op.d)} = l`, `  ${hi(op.d)} = h`, '}')
          return [...lines, ...guard]
        }
        case 'min':
        case 'max': {
          // Math.min/Math.max carry a NaN through, which the guard then unbounds
          const pick = op.f === 'min' ? 'Math.min' : 'Math.max'
          return [
            `${lo(op.d)} = ${pick}(${args.map(lo).join(', ')})`,
            `${hi(op.d)} = ${pick}(${args.map(hi).join(', ')})`,
            ...guard,
          ]
        }
        default:
          return assertUnreachable(op.f)
      }
    }
    case 'sum_frac':
      // x / (x + c) rises with x and falls with c while both are >= 0
      return [
        '{',
        `  const xl = ${lo(op.x)}`,
        `  const xh = ${hi(op.x)}`,
        `  const cl = ${lo(op.c)}`,
        `  const ch = ${hi(op.c)}`,
        '  if (xl >= 0 && cl >= 0 && xl + cl > 0) {',
        `    ${lo(op.d)} = xl / (xl + ch)`,
        `    ${hi(op.d)} = xh / (xh + cl)`,
        '  } else {',
        `    ${lo(op.d)} = ${ANY_LO}`,
        `    ${hi(op.d)} = ${ANY_HI}`,
        '  }',
        '}',
        ...guard,
      ]
    case 'res':
      // res is continuous and decreasing, so the ends swap
      return [
        `${lo(op.d)} = res(${hi(op.a)})`,
        `${hi(op.d)} = res(${lo(op.a)})`,
        ...guard,
      ]
    case 'select':
      return [
        '{',
        `  const xl = ${lo(op.x)}`,
        `  const xh = ${hi(op.x)}`,
        `  const yl = ${lo(op.y)}`,
        `  const yh = ${hi(op.y)}`,
        '  if (xl >= yh) {',
        `    ${lo(op.d)} = ${lo(op.pass)}`,
        `    ${hi(op.d)} = ${hi(op.pass)}`,
        '  } else if (xh < yl) {',
        `    ${lo(op.d)} = ${lo(op.fail)}`,
        `    ${hi(op.d)} = ${hi(op.fail)}`,
        '  } else {',
        `    ${lo(op.d)} = Math.min(${lo(op.pass)}, ${lo(op.fail)})`,
        `    ${hi(op.d)} = Math.max(${hi(op.pass)}, ${hi(op.fail)})`,
        '  }',
        '}',
        ...guard,
      ]
    case 'step':
      // the same select with a constant threshold and constant branches
      return [
        '{',
        `  const xl = ${lo(op.x)}`,
        `  const xh = ${hi(op.x)}`,
        `  if (xl >= ${num(op.y)}) {`,
        `    ${lo(op.d)} = ${num(op.pass)}`,
        `    ${hi(op.d)} = ${num(op.pass)}`,
        `  } else if (xh < ${num(op.y)}) {`,
        `    ${lo(op.d)} = ${num(op.fail)}`,
        `    ${hi(op.d)} = ${num(op.fail)}`,
        '  } else {',
        `    ${lo(op.d)} = ${num(Math.min(op.pass, op.fail))}`,
        `    ${hi(op.d)} = ${num(Math.max(op.pass, op.fail))}`,
        '  }',
        '}',
        ...guard,
      ]
  }
}

/** One op of the lane evaluator: the same arithmetic, at every lane. */
function valueStatements(op: Op): string[] {
  const v = (slot: number) => `v[${slot} * LANES + j]`
  const d = v(op.d)
  switch (op.op) {
    case 'copy':
      // one contiguous block per slot, so the copy is a memmove
      return [
        `v.copyWithin(${op.d} * LANES, ${op.a} * LANES, ${op.a + 1} * LANES)`,
      ]
    case 'fold': {
      const args = op.args
      if (op.f === 'add' || op.f === 'mul') {
        const join = op.f === 'add' ? ' + ' : ' * '
        return [
          'for (let j = 0; j < LANES; j++) {',
          indent(`${d} = ${args.map(v).join(join)}`),
          '}',
        ]
      }
      // min/max compare instead of calling Math.min: a NaN operand keeps the
      // other side, where Math.min would hand the NaN on
      const pick = op.f === 'min' ? '<' : '>'
      const lines = ['for (let j = 0; j < LANES; j++) {']
      args.forEach((arg, i) => lines.push(indent(`const x${i} = ${v(arg)}`)))
      let carried = 'x0'
      for (let i = 1; i < args.length; i++) {
        const last = i === args.length - 1
        const target = last ? d : `m${i}`
        const declare = last ? '' : 'const '
        lines.push(
          indent(
            `${declare}${target} = x${i} ${pick} ${carried} ? x${i} : ${carried}`
          )
        )
        carried = target
      }
      lines.push('}')
      return lines
    }
    case 'sum_frac':
      return [
        'for (let j = 0; j < LANES; j++) {',
        indent(`const x = ${v(op.x)}`),
        indent(`${d} = x / (x + ${v(op.c)})`),
        '}',
      ]
    case 'res':
      return [
        'for (let j = 0; j < LANES; j++) {',
        indent(`${d} = res(${v(op.a)})`),
        '}',
      ]
    case 'select':
      return [
        'for (let j = 0; j < LANES; j++) {',
        indent(
          `${d} = ${v(op.x)} >= ${v(op.y)} ? ${v(op.pass)} : ${v(op.fail)}`
        ),
        '}',
      ]
    case 'step':
      return [
        'for (let j = 0; j < LANES; j++) {',
        indent(
          `${d} = ${v(op.x)} >= ${num(op.y)} ? ${num(op.pass)} : ${num(op.fail)}`
        ),
        '}',
      ]
  }
}

/** One level of source indentation. */
function indent(line: string): string {
  return `  ${line}`
}

/** A number as JS source; `-0`, the infinities and NaN survive the round trip. */
function num(value: number): string {
  return Object.is(value, -0) ? '-0' : String(value)
}
