import { constant } from '@genshin-optimizer/gi/wr'
import type { Interim, Setup } from '../type.js'
import { ComputeWorker } from './ComputeWorker.js'
import { GOSolver } from './GOSolver.js'

/** A coordinator without workers: `interim` only reads and writes its threshold state */
function coordinator(topN: number) {
  const solver = Object.create(GOSolver.prototype)
  Object.assign(solver, {
    topN,
    status: { tested: 0, failed: 0, skipped: 0 },
    buildValues: Array(topN).fill({
      w: undefined,
      val: Number.NEGATIVE_INFINITY,
    }),
  })
  const thresholds: number[] = []
  solver.broadcast = ({ threshold }: { threshold: number }) =>
    thresholds.push(threshold)
  const report = (worker: object, buildValues: number[]) =>
    solver.interim(
      {
        resultType: 'interim',
        buildValues,
        tested: 0,
        failed: 0,
        skipped: 0,
      } satisfies Interim,
      worker
    )
  return { report, thresholds }
}

describe('GOSolver threshold', () => {
  it("counts each worker's latest top N once", () => {
    const { report, thresholds } = coordinator(3)
    const a = {}
    const b = {}
    report(a, [10, 9, 8])
    // a worker reports its whole top N each time, values it reported before included
    report(a, [10, 9, 8])
    report(b, [7])
    // the third best build found so far is 8; a threshold of 9 would let the
    // split worker drop filters holding builds between 8 and 9
    expect(thresholds.at(-1)).toBe(8)

    report(a, [12, 10, 9])
    expect(thresholds.at(-1)).toBe(9)
  })

  it("lets the broadcast raise a worker's threshold, never lower it", () => {
    const setup = {
      command: 'setup',
      arts: {
        base: {},
        values: { flower: [], plume: [], sands: [], goblet: [], circlet: [] },
      },
      optTarget: constant(1),
      constraints: [],
      topN: 3,
    } as unknown as Setup
    const worker = new ComputeWorker(setup, () => {})

    worker.setThreshold(5)
    expect(worker.threshold).toBe(5)
    worker.setThreshold(3)
    expect(worker.threshold).toBe(5)
  })
})
