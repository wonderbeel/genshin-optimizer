/**
 * The floor the search starts from: a hill climb over the largest grids, one
 * slot at a time, that returns the N-th best feasible build it met. The true
 * top N are at least that good, so the seed only affects how much the search
 * skips, not its answer. The random starts use a fixed generator, so a solve is
 * reproducible.
 */
import { Lanes } from './evaluate.js'
import type { Grid } from './grid.js'
import { SLOT_ORDER } from './grid.js'
import { LANES } from './ops.js'
import type { Program } from './program.js'

/** Grids the climb visits, largest first. More cost time for little gain. */
export const SEED_GRIDS = 4
const SEED_STARTS = 2
const SEED_ROUNDS = 8
/** Per unit of constraint missed; puts infeasible builds below any feasible one */
const VIOLATION_PENALTY = 1e15

/**
 * A value at least `topN` feasible builds reach, or undefined if the climb met
 * fewer. `base` holds the keys' base stats.
 */
export function seedBound(
  p: Program,
  base: Float64Array,
  grids: readonly Grid[],
  topN: number
): number | undefined {
  const nk = p.keys.length
  const lanes = new Lanes(p)
  const data = lanes.data
  const objective = p.objective * LANES
  const found = new Map<string, number>()
  let seed = 7
  const random = () =>
    (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff

  /** Score up to `LANES` picks: the objective, or a penalty for constraints missed. */
  const score = (g: Grid, picks: readonly number[][]): number[] => {
    for (let j = 0; j < picks.length; j++) {
      const pick = picks[j]!
      // sum in canonical slot order (`allArtifactSlotKeys`), matching `precompute`
      // and `Solve.offer` bit for bit on constraint boundaries
      for (let k = 0; k < nk; k++) {
        data[k * LANES + j] = base[k]!
      }
      for (let s = 0; s < g.cols.length; s++) {
        const col = g.cols[s]!
        const row = pick[s]! * nk
        for (let k = 0; k < nk; k++) {
          data[k * LANES + j] += col.rows[row + k]!
        }
      }
    }
    lanes.eval(p)
    const out: number[] = []
    for (let j = 0; j < picks.length; j++) {
      let violation = 0
      for (const c of p.constraints) {
        const value = data[c.slot * LANES + j]!
        if (!(value >= c.min)) {
          // a NaN constraint is missed, by an amount the climb cannot measure
          violation += Number.isNaN(value) ? 1 : c.min - value
        }
      }
      if (violation > 0) {
        out.push(-VIOLATION_PENALTY * (1 + violation))
        continue
      }
      const value = data[objective + j]!
      if (Number.isNaN(value)) {
        out.push(Number.NEGATIVE_INFINITY)
        continue
      }
      const pick = picks[j]!
      // key by global artifact indices so grids never collide on local indices
      const key = g.cols.map((col, s) => col.back[pick[s]!]!).join(',')
      found.set(key, value)
      out.push(value)
    }
    return out
  }

  for (const g of [...grids]
    .sort((a, b) => b.builds - a.builds)
    .slice(0, SEED_GRIDS)) {
    const lens = g.cols.map((c) => c.n)
    if (lens.some((n) => n === 0)) {
      continue
    }
    for (let start = 0; start < SEED_STARTS; start++) {
      const pick = lens.map((n) => Math.floor(random() * n))
      let current = score(g, [pick])[0]!
      for (let round = 0; round < SEED_ROUNDS; round++) {
        let improved = false
        for (const s of SLOT_ORDER) {
          const was = pick[s]!
          const others: number[] = []
          for (let i = 0; i < lens[s]!; i++) {
            if (i !== was) {
              others.push(i)
            }
          }
          let best = was
          // every other candidate of this slot, a batch of lanes at a time
          for (let at = 0; at < others.length; at += LANES) {
            const chunk = others.slice(at, at + LANES)
            const picks = chunk.map((i) => {
              const next = [...pick]
              next[s] = i
              return next
            })
            const values = score(g, picks)
            for (let x = 0; x < chunk.length; x++) {
              if (values[x]! > current) {
                current = values[x]!
                best = chunk[x]!
              }
            }
          }
          pick[s] = best
          improved ||= best !== was
        }
        if (!improved) {
          break
        }
      }
    }
  }

  const values = [...found.values()].sort((a, b) => b - a)
  const bound = values[topN - 1]
  return bound !== undefined && Number.isFinite(bound) ? bound : undefined
}
