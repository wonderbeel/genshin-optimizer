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
import type { Facts } from './facts.js'
import { mulPlain, sumFracPlain } from './facts.js'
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
 * Ops per lane loop of the fused interval pass (`fusedIntervals`). A loop keeps
 * its ops' ends in locals, and past a handful of them V8 spills: on vesna, zibai
 * and sandrone 8 measured fastest, 4 close, 12 slower, and 24 slower than one
 * loop per op.
 */
const FUSED_OPS = 8

/**
 * A pass as functions of at most `OPS_PER_CHUNK` ops each, called in order by a
 * generated wrapper with one call site per chunk, so every call stays
 * monomorphic.
 */
function chunked(name: string, params: string, ops: string[][]): unknown {
  const bodies: string[] = []
  for (let i = 0; i < ops.length; i += OPS_PER_CHUNK) {
    bodies.push(
      ops
        .slice(i, i + OPS_PER_CHUNK)
        .flat()
        .join('\n')
    )
  }
  return sequenced(name, params, bodies)
}

/** `bodies` as one function each, called in order by a generated wrapper. */
function sequenced(
  name: string,
  params: string,
  bodies: readonly string[]
): unknown {
  const parts = bodies.map((body, i) => cached(`${name}${i}`, params, body))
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

/** Interval passes generated for a solve's facts; the facts belong to one program. */
const BY_FACTS = new WeakMap<Facts, Generated['intervals']>()

/**
 * The interval pass of `p` for a solve whose slots obey `facts` (`facts.ts`), or
 * the generic one without facts. The same ranges as the generic pass wherever
 * the facts hold, for less work.
 */
export function intervalsFor(
  p: Program,
  facts: Facts | undefined
): Generated['intervals'] {
  if (facts === undefined) return generatedFor(p).intervals
  let fn = BY_FACTS.get(facts)
  if (fn === undefined) {
    fn = sequenced(
      'intervals',
      'lo, hi',
      fusedIntervals(p, facts)
    ) as Generated['intervals']
    BY_FACTS.set(facts, fn)
  }
  return fn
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
 * With `facts`, a slot proven finite holds no NaN, and an op on finite inputs
 * cannot make one.
 */
function intervalOps(p: Program): string[][] {
  const maybeNaN = nanSlots(p)
  return p.ops.map((op) => [
    `// ${describe(op)}`,
    ...intervalStatements(op, maybeNaN),
  ])
}

/**
 * The interval pass for a job's facts, fused: one lane loop per chunk of ops.
 * Only the ends something reads are computed (`liveEnds`), ops nothing reads are
 * left out, and an `endwise` op keeps its ends in locals, written to the
 * register file only when a later chunk or the search reads them; one loop per
 * op read every input from memory and wrote every output back. Other ops run
 * as in the generic pass, once their inputs are in the file.
 */
function fusedIntervals(p: Program, facts: Facts): string[] {
  const maybeNaN = nanSlots(p, facts)
  const live = liveEnds(p, facts)
  const ops = p.ops.filter((op) => live.lo[op.d] === 1 || live.hi[op.d] === 1)
  const chunks: Op[][] = []
  for (let i = 0; i < ops.length; i += FUSED_OPS) {
    chunks.push(ops.slice(i, i + FUSED_OPS))
  }
  // the last chunk reading each slot; the search reads the objective and constraints
  const lastRead = new Int32Array(p.slots).fill(-1)
  chunks.forEach((chunk, c) => {
    for (const op of chunk) {
      for (const s of inputs(op)) {
        lastRead[s] = c
      }
    }
  })
  lastRead[p.objective] = chunks.length
  for (const c of p.constraints) {
    lastRead[c.slot] = chunks.length
  }

  return chunks.map((chunk, c) => {
    /** slots computed in this chunk: their ends' locals, and whether they are in the file */
    const local = new Map<
      number,
      { lo?: string; hi?: string; stored: boolean }
    >()
    const lines: string[] = []
    const read = (s: number, end: 'lo' | 'hi') =>
      local.get(s)?.[end] ?? `${end}[${s * LANES} + j]`
    const store = (s: number) => {
      const held = local.get(s)
      if (held === undefined || held.stored) {
        return
      }
      if (held.lo !== undefined) {
        lines.push(`lo[${s * LANES} + j] = ${held.lo}`)
      }
      if (held.hi !== undefined) {
        lines.push(`hi[${s * LANES} + j] = ${held.hi}`)
      }
      held.stored = true
    }
    for (const op of chunk) {
      lines.push(`// ${describe(op)}`)
      if (!endwise(op, facts, maybeNaN)) {
        for (const s of inputs(op)) {
          store(s)
        }
        // its output is in the file only
        local.delete(op.d)
        lines.push(...intervalStatements(op, maybeNaN, facts, true))
        continue
      }
      const ends = endExpressions(op, read)
      lines.push(...ends.setup)
      const held: { lo?: string; hi?: string; stored: boolean } = {
        stored: false,
      }
      if (live.lo[op.d]) {
        held.lo = `l${op.d}`
        lines.push(`const l${op.d} = ${ends.lo}`)
      }
      if (live.hi[op.d]) {
        held.hi = `h${op.d}`
        lines.push(`const h${op.d} = ${ends.hi}`)
      }
      local.set(op.d, held)
      if (lastRead[op.d] > c) {
        store(op.d)
      }
    }
    return [
      'for (let j = 0; j < LANES; j++) {',
      ...lines.map(indent),
      '}',
    ].join('\n')
  })
}

/** The slots whose range may hold a NaN end before the pass runs (see `intervalOps`). */
function nanSlots(p: Program, facts?: Facts): Set<number> {
  const maybeNaN = new Set<number>()
  for (let k = 0; k < p.keys.length; k++) {
    if (!facts?.finite[k]) {
      maybeNaN.add(k)
    }
  }
  for (const c of p.consts) {
    if (Number.isNaN(c.value)) {
      maybeNaN.add(c.slot)
    }
  }
  return maybeNaN
}

/**
 * Whether each end of `op`'s range follows from one end of each input, with no
 * NaN check that reads both: sums, products of non-negative ranges, min and max,
 * `res`, the rising branch of `sum_frac`, thresholds (a set bonus) and selects,
 * on inputs that cannot be NaN. A select reads both ends of its condition and
 * the matching end of its branches.
 */
function endwise(op: Op, facts: Facts, maybeNaN: ReadonlySet<number>): boolean {
  switch (op.op) {
    case 'copy':
    case 'res':
      return !maybeNaN.has(op.a)
    case 'fold':
      switch (op.f) {
        case 'add':
          return op.args.every((s) => facts.finite[s])
        case 'mul':
          return (
            mulPlain(op.args, facts) && op.args.every((s) => facts.nonneg[s])
          )
        case 'min':
        case 'max':
          return op.args.every((s) => !maybeNaN.has(s))
      }
      return false
    case 'sum_frac':
      return sumFracPlain(op.x, op.c, facts)
    case 'step':
      return (
        !maybeNaN.has(op.x) && !Number.isNaN(op.pass) && !Number.isNaN(op.fail)
      )
    case 'select':
      return inputs(op).every((s) => !maybeNaN.has(s))
  }
}

/**
 * The ends of each slot the pass must compute: the search only reads the high
 * end of the objective and of each constraint (`hopelessLane`), and in a formula
 * that mostly rises with its stats, most low ends feed nothing it reads.
 */
export function liveEnds(
  p: Program,
  facts: Facts
): { lo: Uint8Array; hi: Uint8Array } {
  const maybeNaN = nanSlots(p, facts)
  const lo = new Uint8Array(p.slots)
  const hi = new Uint8Array(p.slots)
  hi[p.objective] = 1
  for (const c of p.constraints) {
    hi[c.slot] = 1
  }
  for (let i = p.ops.length - 1; i >= 0; i--) {
    const op = p.ops[i]!
    const needLo = lo[op.d] === 1
    const needHi = hi[op.d] === 1
    if (!needLo && !needHi) {
      continue
    }
    if (!endwise(op, facts, maybeNaN)) {
      for (const s of inputs(op)) {
        lo[s] = 1
        hi[s] = 1
      }
      continue
    }
    /** the inputs' `same` end feeds the output's, their other end the opposite one */
    const feed = (slots: readonly number[], same: boolean) => {
      for (const s of slots) {
        if (needLo) (same ? lo : hi)[s] = 1
        if (needHi) (same ? hi : lo)[s] = 1
      }
    }
    switch (op.op) {
      case 'copy':
        feed([op.a], true)
        break
      case 'fold':
        feed(op.args, true)
        break
      case 'res':
        // decreasing: the ends swap
        feed([op.a], false)
        break
      case 'sum_frac':
        // rises with x, falls with c
        feed([op.x], true)
        feed([op.c], false)
        break
      case 'step':
        // rises with x when it passes the larger value, falls otherwise
        feed([op.x], op.pass >= op.fail)
        break
      case 'select':
        // the condition decides between the branches, so both of its ends count
        for (const s of [op.x, op.y]) {
          lo[s] = 1
          hi[s] = 1
        }
        feed([op.pass, op.fail], true)
        break
    }
  }
  return { lo, hi }
}

/**
 * An `endwise` op's low and high end as expressions over `read`, and any
 * statements they need first (a select's comparisons).
 */
function endExpressions(
  op: Op,
  read: (slot: number, end: 'lo' | 'hi') => string
): { setup: string[]; lo: string; hi: string } {
  const lo = (s: number) => read(s, 'lo')
  const hi = (s: number) => read(s, 'hi')
  switch (op.op) {
    case 'copy':
      return { setup: [], lo: lo(op.a), hi: hi(op.a) }
    case 'fold': {
      const args = op.args
      switch (op.f) {
        case 'add':
          return {
            setup: [],
            lo: args.map(lo).join(' + '),
            hi: args.map(hi).join(' + '),
          }
        case 'mul':
          return {
            setup: [],
            lo: args.map(lo).join(' * '),
            hi: args.map(hi).join(' * '),
          }
        case 'min':
        case 'max': {
          const pick = op.f === 'min' ? 'Math.min' : 'Math.max'
          return {
            setup: [],
            lo: `${pick}(${args.map(lo).join(', ')})`,
            hi: `${pick}(${args.map(hi).join(', ')})`,
          }
        }
      }
      break
    }
    case 'res':
      // decreasing: the ends swap
      return { setup: [], lo: `res(${hi(op.a)})`, hi: `res(${lo(op.a)})` }
    case 'sum_frac':
      return {
        setup: [],
        lo: `${lo(op.x)} / (${lo(op.x)} + ${hi(op.c)})`,
        hi: `${hi(op.x)} / (${hi(op.x)} + ${lo(op.c)})`,
      }
    case 'select': {
      const always = `a${op.d}`
      const never = `n${op.d}`
      const both = (pick: string, end: (s: number) => string) =>
        `${always} ? ${end(op.pass)} : ${never} ? ${end(op.fail)} : ${pick}(${end(op.pass)}, ${end(op.fail)})`
      return {
        setup: [
          `const ${always} = ${lo(op.x)} >= ${hi(op.y)}`,
          `const ${never} = ${hi(op.x)} < ${lo(op.y)}`,
        ],
        lo: both('Math.min', lo),
        hi: both('Math.max', hi),
      }
    }
    case 'step': {
      // a block that straddles the threshold takes the lesser value at its low
      // end and the greater at its high end, which the matching end of x picks
      const pick = (x: string) =>
        `${x} >= ${num(op.y)} ? ${num(op.pass)} : ${num(op.fail)}`
      return op.pass >= op.fail
        ? { setup: [], lo: pick(lo(op.x)), hi: pick(hi(op.x)) }
        : { setup: [], lo: pick(hi(op.x)), hi: pick(lo(op.x)) }
    }
  }
  throw new Error(`kernel: no end expressions for ${describe(op)}`)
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
function intervalStatements(
  op: Op,
  maybeNaN: ReadonlySet<number>,
  facts?: Facts,
  fused = false
): string[] {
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
  // inside a fused lane loop, an op is a block of its own
  const loop = (body: string[]) =>
    fused
      ? ['{', ...body.map(indent), '}']
      : ['for (let j = 0; j < LANES; j++) {', ...body.map(indent), '}']
  switch (op.op) {
    case 'copy': {
      if (!reads && fused) {
        return loop([
          `const l = ${lo(op.a)}`,
          `const h = ${hi(op.a)}`,
          ...store(false),
        ])
      }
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
            ...store(!args.every((s) => facts?.finite[s])),
          ])
        case 'mul': {
          const plain = facts !== undefined && mulPlain(args, facts)
          if (plain && args.every((s) => facts.nonneg[s])) {
            // non-negative ends: the low ends' product is the least of the four
            // products at every step, the high ends' the greatest
            return loop([
              `const l = ${args.map(lo).join(' * ')}`,
              `const h = ${args.map(hi).join(' * ')}`,
              ...store(false),
            ])
          }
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
              ...(plain
                ? [
                    '  l = Math.min(ll, lh, hl, hh)',
                    '  h = Math.max(ll, lh, hl, hh)',
                  ]
                : [
                    '  if (ll !== ll || lh !== lh || hl !== hl || hh !== hh) {',
                    `    l = ${ANY_LO}`,
                    `    h = ${ANY_HI}`,
                    '  } else {',
                    '    l = Math.min(ll, lh, hl, hh)',
                    '    h = Math.max(ll, lh, hl, hh)',
                    '  }',
                  ]),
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
      if (facts !== undefined && sumFracPlain(op.x, op.c, facts)) {
        return loop([
          `const xl = ${lo(op.x)}`,
          `const xh = ${hi(op.x)}`,
          `const l = xl / (xl + ${hi(op.c)})`,
          `const h = xh / (xh + ${lo(op.c)})`,
          ...store(false),
        ])
      }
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
