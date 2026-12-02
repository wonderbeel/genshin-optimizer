import { allArtifactSlotKeys } from '@genshin-optimizer/gi/consts'
import type { NumNode, OptNode } from '@genshin-optimizer/gi/wr'
import {
  constant,
  dynRead,
  frac,
  max,
  min,
  prod,
  res,
  sum,
  threshold,
} from '@genshin-optimizer/gi/wr'
import type { ArtifactsBySlot, RequestFilter } from '../common.js'
import { countBuilds } from '../common.js'
import type { Interim, Setup } from '../type.js'
import { ComputeWorker } from './ComputeWorker.js'

const TOP_N = 4

/**
 * Deterministic stats per piece; two sets, alternating. The hash is not
 * additive in (slot, piece), so swapping pieces between slots does not give two
 * builds the same sums, and the tests compare values without exact ties.
 */
function artsWith(perSlot: number): ArtifactsBySlot {
  return {
    base: { atk: 340, hp: 4780, critRate: 5 },
    values: Object.fromEntries(
      allArtifactSlotKeys.map((slot, s) => [
        slot,
        [...Array(perSlot).keys()].map((i) => {
          const h = ((s * 37 + i + 1) ** 3 + s * 1013) % 100003
          const stat = (scale: number, step: number) =>
            scale + ((h * step) % 1000) / 10 + ((h * (step + 3)) % 97) / 970
          return {
            id: `${slot}-${i}`,
            set: i % 2 ? 'GladiatorsFinale' : 'NoblesseOblige',
            values: {
              atk: stat(10, 37),
              hp: stat(200, 53),
              critRate: stat(3, 11),
            },
          }
        }),
      ])
    ) as unknown as ArtifactsBySlot['values'],
  }
}

/** Every numeric op the kernel lowers: sum, prod, min, max, frac, res, threshold. */
function objective(): NumNode {
  const atk = dynRead('atk')
  const hp = dynRead('hp')
  const crit = dynRead('critRate')
  return prod(
    sum(prod(atk, constant(1e8)), prod(hp, constant(1e4)), crit),
    res(frac(hp, atk)),
    max(constant(1), min(crit, constant(30))),
    sum(
      constant(1),
      threshold(crit, constant(20), constant(0.001), constant(0))
    )
  )
}

const everything = Object.fromEntries(
  allArtifactSlotKeys.map((slot) => [
    slot,
    { kind: 'exclude', sets: new Set() },
  ])
) as RequestFilter

type Options = {
  minCrit?: number
  floor?: number
  perSlot?: number
  /** the kernel's report interval; 0 reports at every look at the clock */
  reportMs?: number
  /** a threshold that arrives with the first report, as another worker's would */
  lateFloor?: number
  /** with the kernel: all filters in one `searchFilters`, as a `search` command */
  batch?: boolean
  /** plot the objective against HP, as a graph target does */
  plot?: boolean
}

/** Solve `filters` on one worker and return its top N, plus the counts it reported. */
async function run(
  kernel: boolean,
  filters: RequestFilter[],
  {
    minCrit,
    floor,
    perSlot = 4,
    reportMs,
    lateFloor,
    batch,
    plot,
  }: Options = {}
) {
  const reports: Interim[] = []
  const setup: Setup = {
    command: 'setup',
    arts: artsWith(perSlot),
    optTarget: objective() as OptNode,
    constraints:
      minCrit === undefined
        ? []
        : [{ value: dynRead('critRate') as OptNode, min: minCrit }],
    plotBase: plot ? (dynRead('hp') as OptNode) : undefined,
    topN: TOP_N,
    kernel,
    kernelReportMs: reportMs,
  }
  const worker = new ComputeWorker(setup, (r) => {
    reports.push(r)
    if (lateFloor !== undefined && reports.length === 1)
      worker.setThreshold(lateFloor)
  })
  if (floor !== undefined) worker.setThreshold(floor)
  if (batch && worker.kernel) await worker.searchFilters(filters)
  else for (const filter of filters) await worker.compute(filter)
  worker.refresh(true)
  const builds = worker.builds.map((b) => ({
    value: b.value,
    ids: b.artifactIds.join(','),
  }))
  const seen = reports.reduce((n, r) => n + r.tested + r.skipped, 0)
  return {
    builds,
    plotData: worker.plotData,
    seen,
    reports: reports.length,
    total: countBuilds(setup.arts),
  }
}

type Kept = Awaited<ReturnType<typeof run>>['builds']

/**
 * The same values (to 1e-12) in the same order, and the same builds behind each
 * value. The kernel's builds are scored on the unpruned graph and the loop's on
 * the graph `pruneAll` folded, so values can differ in the last digit.
 */
function expectSame(got: Kept, want: Kept) {
  expect(got).toHaveLength(want.length)
  got.forEach((b, i) => {
    const w = want[i]!.value
    expect(Math.abs(b.value - w)).toBeLessThanOrEqual(Math.abs(w) * 1e-12)
  })
  const byValue = (builds: Kept) =>
    builds.map((b) =>
      builds
        .filter((o) => o.value === b.value)
        // a build's ids come in slot order by piece count, which pruning changes
        .map((o) => o.ids.split(',').sort().join(','))
        .sort()
    )
  expect(byValue(got)).toEqual(byValue(want))
}

describe('ComputeWorker with the kernel', () => {
  it('keeps the same builds as enumerating every build', async () => {
    const got = await run(true, [everything])
    expect(got.builds).toHaveLength(TOP_N)
    expectSame(got.builds, (await run(false, [everything])).builds)
  })

  it('keeps the same builds across several filters', async () => {
    // flower split by set: disjoint, together the whole space
    const filters = ['GladiatorsFinale', 'NoblesseOblige'].map(
      (set) =>
        ({
          ...everything,
          flower: { kind: 'required', sets: new Set([set]) },
        }) as RequestFilter
    )
    expectSame(
      (await run(true, filters)).builds,
      (await run(false, filters)).builds
    )
  })

  it('keeps the same builds searching set permutations as one batch', async () => {
    // one set per slot: 32 disjoint filters, together the whole space, as
    // `artSetPerm` hands them out for a rainbow exclusion
    const sets = ['GladiatorsFinale', 'NoblesseOblige'] as const
    const filters = [...Array(32).keys()].map(
      (n) =>
        Object.fromEntries(
          allArtifactSlotKeys.map((slot, s) => [
            slot,
            { kind: 'required', sets: new Set([sets[(n >> s) & 1]]) },
          ])
        ) as RequestFilter
    )
    const got = await run(true, filters, { batch: true, reportMs: 0 })
    expect(got.seen).toBe(got.total)
    expectSame(got.builds, (await run(false, filters)).builds)
  })

  it('enforces constraints the same way', async () => {
    const got = await run(true, [everything], { minCrit: 30 })
    expect(got.builds.length).toBeGreaterThan(0)
    expectSame(
      got.builds,
      (await run(false, [everything], { minCrit: 30 })).builds
    )
  })

  it('starts from the threshold another worker reached', async () => {
    // the reference comes from the kernel too, so the floor is a value the
    // same scorer produced
    const all = (await run(true, [everything])).builds
    // the 2nd best value: only the builds at or above it may be kept
    const floor = all[1]!.value
    const got = await run(true, [everything], { floor })
    expectSame(
      got.builds,
      all.filter((b) => b.value >= floor)
    )
  })

  it('reports every build as tested or skipped', async () => {
    const got = await run(true, [everything])
    expect(got.seen).toBe(got.total)
  })

  it('reports inside a filter and keeps the same builds', async () => {
    // 8 pieces per slot: 64 (sands, goblet) blocks, a look at the clock per 16
    const got = await run(true, [everything], { perSlot: 8, reportMs: 0 })
    expect(got.reports).toBeGreaterThan(2)
    expect(got.seen).toBe(got.total)
    expectSame(
      got.builds,
      (await run(false, [everything], { perSlot: 8 })).builds
    )
  })

  it('enumerates with a plot, so every value of the plotted stat is kept', async () => {
    const got = await run(true, [everything], { plot: true, batch: true })
    const want = await run(false, [everything], { plot: true })
    expect(got.plotData?.size).toBeGreaterThan(TOP_N)
    expect(got.plotData).toEqual(want.plotData)
  })

  it('takes in a threshold that arrives inside a filter', async () => {
    const all = (await run(true, [everything], { perSlot: 8 })).builds
    const lateFloor = all[1]!.value
    const got = await run(true, [everything], {
      perSlot: 8,
      reportMs: 0,
      lateFloor,
    })
    expectSame(
      got.builds,
      all.filter((b) => b.value >= lateFloor)
    )
    expect(got.seen).toBe(got.total)
  })

  it('breaks ties by sorted artifact ids the same way as enumerating', async () => {
    // Array order is reversed relative to artifact id order, and every piece
    // has identical stats so all builds tie at the exact same value.
    const arts: ArtifactsBySlot = {
      base: { atk: 100 },
      values: Object.fromEntries(
        allArtifactSlotKeys.map((slot) => [
          slot,
          [2, 1, 0].map((n) => ({
            id: `${slot}-${n}`,
            set: 'GladiatorsFinale',
            values: { atk: 50 },
          })),
        ])
      ) as unknown as ArtifactsBySlot['values'],
    }
    const solveWith = async (kernel: boolean) => {
      const worker = new ComputeWorker(
        {
          command: 'setup',
          arts,
          optTarget: dynRead('atk') as OptNode,
          constraints: [],
          plotBase: undefined,
          topN: TOP_N,
          kernel,
        },
        () => {}
      )
      await worker.compute(everything)
      worker.refresh(true)
      return worker.builds.map((b) => ({
        value: b.value,
        ids: [...b.artifactIds].sort().join(','),
      }))
    }
    expect(await solveWith(true)).toEqual(await solveWith(false))
  })
})
