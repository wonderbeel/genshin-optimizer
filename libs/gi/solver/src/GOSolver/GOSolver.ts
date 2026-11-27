import { optimize } from '@genshin-optimizer/gi/wr'
import {
  countBuilds,
  mergeBuilds,
  pruneAll,
  pruneExclusion,
} from '../common.js'
import { WorkerCoordinator } from '../coordinator.js'
import type {
  Count,
  FinalizeResult,
  Interim,
  OptProblemInput,
  Setup,
  WorkerCommand,
  WorkerResult,
} from '../type.js'

/**
 * Filters per worker with the kernel. Its search does the bounding inside a
 * filter, so the split only has to share the work out: a few filters per worker
 * even out their uneven cost without making the split itself the bottleneck.
 */
const KERNEL_FILTERS_PER_WORKER = 6

export type GOSolverOptions = {
  /** search filters with the kernel (`kernel/`) instead of enumerating them */
  kernel?: boolean
  /**
   * With the kernel: ms between progress reports inside a filter, each followed
   * by a look at the threshold the other workers reached (default 100;
   * `Infinity` reports once per filter)
   */
  kernelReportMs?: number
  /** log one line per solve (options, counts, times, top values) to the console */
  log?: boolean
}

export class GOSolver extends WorkerCoordinator<WorkerCommand, WorkerResult> {
  private maxIterateSize = 32_000_000
  private status: Record<
    | 'tested'
    | 'failed'
    | 'skipped'
    | 'total'
    | 'testedPerSecond'
    | 'skippedPerSecond',
    number
  >
  private exclusion: Count['exclusion']
  private topN: number
  private buildValues: { w: Worker; val: number }[]
  private finalizedResults: FinalizeResult[] = []
  private options: GOSolverOptions
  private numWorker: number
  private created: number

  constructor(
    problem: OptProblemInput,
    status: GOSolver['status'],
    numWorker: number,
    options: GOSolverOptions = {}
  ) {
    const created = performance.now()
    const { kernel = false, kernelReportMs } = options
    const workers = Array(numWorker)
      .fill(Number.NaN)
      .map(
        (_) =>
          new Worker(new URL('./BackgroundWorker.ts', import.meta.url), {
            type: 'module',
          })
      )
    super(workers, ['iterate', 'search', 'split', 'count'], (r, w) => {
      switch (r.resultType) {
        case 'interim':
          this.interim(r, w)
          break
        case 'finalize':
          this.finalizedResults.push(r)
          break
        case 'count':
          this.status.total = r.count
          break
        case 'err':
          this.onError(r)
          break
      }
    })
    const { exclusion, topN } = problem
    this.status = status
    this.exclusion = exclusion
    this.topN = topN
    this.status.total = Number.NaN
    this.status.testedPerSecond = 0
    this.status.skippedPerSecond = 0
    this.buildValues = Array(topN).fill({
      w: undefined as any,
      val: Number.NEGATIVE_INFINITY,
    })

    const setup = this.preprocess(problem)
    if (kernel)
      this.maxIterateSize = Math.max(
        this.maxIterateSize,
        Math.ceil(
          countBuilds(setup.arts) / (numWorker * KERNEL_FILTERS_PER_WORKER)
        )
      )

    this.notifiedBroadcast({ ...setup, kernel, kernelReportMs })
    this.options = options
    this.numWorker = numWorker
    this.created = created
  }

  /**
   * The options set for this browser. Preview build: the kernel and the log line
   * are on unless `localStorage['go-solver-kernel']` / `['go-solver-log']` is
   * 'off'; `localStorage['go-solver-kernel-report-ms']` sets the report interval.
   */
  static requestedOptions(): GOSolverOptions {
    try {
      const storage = globalThis.localStorage
      const reportMs = Number(storage?.getItem('go-solver-kernel-report-ms'))
      return {
        kernel: storage?.getItem('go-solver-kernel') !== 'off',
        ...(reportMs > 0 ? { kernelReportMs: reportMs } : {}),
        log: storage?.getItem('go-solver-log') !== 'off',
      }
    } catch {
      return {}
    }
  }

  async solve() {
    const { exclusion, maxIterateSize } = this
    this.finalizedResults = []
    const started = performance.now()

    // Cleanup function from the BPS tracker
    const stopTracking = this.trackBuildsPerSecond()

    await this.execute([{ command: 'count', exclusion, maxIterateSize }])
    stopTracking()
    this.notifiedBroadcast({ command: 'finalize' })
    await this.execute([])
    if (this.options.log) this.log(started)
    return this.finalizedResults
  }

  /** One JSON line for a bench to collect: what ran, how long, what it found. */
  private log(started: number) {
    const now = performance.now()
    const stats = this.finalizedResults.map((r) => r.stats)
    const sum = (key: 'filters' | 'kernelFilters' | 'reports') =>
      stats.reduce((n, s) => n + (s?.[key] ?? 0), 0)
    const merge = (parts: (Record<string, number> | undefined)[]) => {
      const out: Record<string, number> = {}
      for (const part of parts)
        for (const [key, value] of Object.entries(part ?? {}))
          out[key] = Math.round((out[key] ?? 0) + value)
      return out
    }
    const { tested, failed, skipped, total } = this.status
    console.info(
      `[GOSolver] ${JSON.stringify({
        kernel: this.options.kernel === true,
        kernelReportMs: this.options.kernelReportMs ?? 100,
        workers: this.numWorker,
        maxIterateSize: this.maxIterateSize,
        topN: this.topN,
        total,
        tested,
        failed,
        skipped,
        preprocessMs: Math.round(started - this.created),
        solveMs: Math.round(now - started),
        filters: sum('filters'),
        kernelFilters: sum('kernelFilters'),
        reports: sum('reports'),
        busyMs: stats.map((s) => Math.round(s?.busyMs ?? 0)),
        times: merge(stats.map((s) => s?.times)),
        counts: merge(stats.map((s) => s?.counts)),
        top: mergeBuilds(
          this.finalizedResults.map((r) => r.builds),
          this.topN
        ).map((b) => b.value),
      })}`
    )
  }

  preprocess({
    plotBase,
    optimizationTarget,
    arts,
    topN,
    exclusion,
    constraints,
  }: OptProblemInput): Setup {
    constraints = constraints.filter((x) => x.min > Number.NEGATIVE_INFINITY)

    let nodes = [...constraints.map((x) => x.value), optimizationTarget]
    const minimums = [
      ...constraints.map((x) => x.min),
      Number.NEGATIVE_INFINITY,
    ]
    if (plotBase) {
      nodes.push(plotBase)
      minimums.push(Number.NEGATIVE_INFINITY)
    }

    nodes = pruneExclusion(nodes, exclusion)
    nodes = optimize(nodes, {}, (_) => false)
    ;({ nodes, arts } = pruneAll(nodes, minimums, arts, topN, exclusion, {
      reaffine: true,
      pruneArtRange: true,
      pruneNodeRange: true,
      pruneOrder: true,
    }))
    nodes = optimize(nodes, {}, (_) => false)

    if (plotBase) plotBase = nodes.pop()
    const optTarget = nodes.pop()!

    return {
      command: 'setup',
      arts,
      optTarget,
      plotBase,
      topN,
      constraints: nodes.map((value, i) => ({ value, min: minimums[i] })),
    }
  }

  /** Tracks number of builds processed per second. Returns a cleanup function to be called once Artifact Optimization is complete. */
  private trackBuildsPerSecond() {
    let lastTime = performance.now()
    let lastTested = 0
    let lastSkipped = 0

    let intervalId: NodeJS.Timeout | null = null
    const cleanup = () => {
      if (intervalId) {
        clearInterval(intervalId)
        intervalId = null
      }
    }

    try {
      intervalId = setInterval(() => {
        const currentTime = performance.now()
        const elapsedTime = (currentTime - lastTime) / 1000 // in seconds
        const testedDifference = this.status.tested - lastTested
        const skippedDifference = this.status.skipped - lastSkipped

        if (elapsedTime !== 0) {
          this.status.testedPerSecond = testedDifference / elapsedTime
          this.status.skippedPerSecond = skippedDifference / elapsedTime
        }

        lastTime = currentTime
        lastTested = this.status.tested
        lastSkipped = this.status.skipped
      }, 1000)
    } catch (e) {
      cleanup()
      throw e
    }

    // Return a cleanup function to stop the interval
    return cleanup
  }

  /** Returns a new `threshold` if altered */
  private interim(r: Interim, worker: Worker) {
    this.status.tested += r.tested
    this.status.failed += r.failed
    this.status.skipped += r.skipped

    if (r.buildValues) {
      const { topN } = this,
        oldThreshold =
          this.buildValues[topN - 1].val ?? Number.NEGATIVE_INFINITY

      this.buildValues = this.buildValues.filter(({ w }) => w !== worker)
      this.buildValues.push(
        ...r.buildValues.map((val) => ({ w: worker!, val }))
      )
      this.buildValues.sort((a, b) => b.val - a.val).splice(topN)

      const threshold =
        this.buildValues[topN - 1].val ?? Number.NEGATIVE_INFINITY
      if (oldThreshold !== threshold)
        this.broadcast({ command: 'threshold', threshold })
    }
  }
}
