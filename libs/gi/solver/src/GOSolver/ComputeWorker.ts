import { allArtifactSlotKeys } from '@genshin-optimizer/gi/consts'
import type { OptNode } from '@genshin-optimizer/gi/wr'
import { optimize, precompute } from '@genshin-optimizer/gi/wr'
import type {
  ArtifactBuildData,
  ArtifactsBySlot,
  PlotData,
  RequestFilter,
  SolverBuild,
} from '../common.js'
import {
  compareBuilds,
  countBuilds,
  FilterIndex,
  filterArts,
  mergePlot,
  pruneAll,
} from '../common.js'
import type { KernelBuild } from '../kernel/index.js'
import { solveKernelAsync } from '../kernel/index.js'
import type { Interim, Setup, WorkerStats } from '../type.js'

export class ComputeWorker {
  builds: SolverBuild[] = []
  buildValues: number[] | undefined = undefined
  plotData: PlotData | undefined
  threshold = Number.NEGATIVE_INFINITY
  topN: number
  min: number[]
  /** search each filter with the kernel instead of enumerating it (no plot) */
  kernel: boolean
  /** with the kernel: ms between progress reports inside a filter */
  reportMs: number
  stats: WorkerStats = {
    filters: 0,
    kernelFilters: 0,
    busyMs: 0,
    reports: 0,
    times: {},
    counts: {},
  }
  private add(to: Record<string, number>, key: string, value: number) {
    to[key] = (to[key] ?? 0) + value
  }

  arts: ArtifactsBySlot
  nodes: OptNode[]
  /** with the kernel: `arts` by set, for the filters' grids */
  private index: FilterIndex | undefined
  /** with the kernel: `nodes` over all of `arts`, to score the kernel's builds */
  private rescorer: ((b: ArtifactBuildData[]) => number[]) | undefined

  callback: (interim: Interim) => void

  constructor(
    {
      arts,
      optTarget,
      constraints,
      plotBase,
      topN,
      kernel,
      kernelReportMs,
    }: Setup,
    callback: (interim: Interim) => void
  ) {
    this.kernel = kernel === true
    this.reportMs = kernelReportMs ?? 100
    this.arts = arts
    this.min = constraints.map((x) => x.min)
    this.topN = topN
    this.callback = callback
    this.nodes = constraints.map((x) => x.value)
    this.nodes.push(optTarget)
    if (plotBase) {
      this.plotData = {}
      this.nodes.push(plotBase)
    }
    this.nodes = optimize(this.nodes, {}, (_) => false)
  }

  setThreshold(newThreshold: number) {
    if (newThreshold > this.threshold) this.threshold = newThreshold
  }
  async compute(filter: RequestFilter) {
    if (this.kernel && !this.plotData) return this.searchFilters([filter])
    const started = performance.now()
    let last = started
    const lap = (key: string) => {
      const now = performance.now()
      this.add(this.stats.times, key, now - last)
      last = now
    }
    const { min } = this
    let preArts = filterArts(this.arts, filter)
    const totalCount = countBuilds(preArts),
      oldMaxBuildCount = this.builds.length
    lap('filter')

    let nodes = this.nodes
    ;({ nodes, arts: preArts } = pruneAll(
      nodes,
      min,
      preArts,
      this.topN,
      {},
      {
        pruneArtRange: true,
        pruneNodeRange: true,
      }
    ))
    lap('prune')
    const arts = Object.values(preArts.values).sort(
      (a, b) => a.length - b.length
    )
    const compute = precompute(
      nodes,
      preArts.base,
      (f) => f.path[1],
      arts.length
    )
    lap('precompute')

    const buffer = Array<ArtifactBuildData>(arts.length)
    const count = {
      tested: 0,
      failed: 0,
      skipped: totalCount - countBuilds(preArts),
    }

    const permute = (i: number) => {
      if (i < 0) {
        const result = compute(buffer)
        if (min.every((m, i) => m <= result[i])) {
          const value = result[min.length],
            { builds, plotData } = this
          let build: SolverBuild | undefined
          if (value >= this.threshold) {
            build = {
              value,
              artifactIds: buffer.map((x) => x.id).filter((id) => id),
            }
            builds.push(build)
          }
          if (plotData) {
            const x = result[min.length + 1]
            if (!plotData[x] || plotData[x]!.value < value) {
              if (!build)
                build = {
                  value,
                  artifactIds: buffer.map((x) => x.id).filter((id) => id),
                }
              build.plot = x
              plotData[x] = build
            }
          }
        } else count.failed += 1
        return
      }
      arts[i].forEach((art) => {
        buffer[i] = art
        permute(i - 1)
      })
      if (i === 0) {
        count.tested += arts[0].length
        if (count.tested > 1 << 16) this.interimReport(count)
      }
    }

    permute(arts.length - 1)
    lap('permute')
    this.stats.filters++
    this.stats.busyMs += performance.now() - started
    this.interimReport(count, this.builds.length > oldMaxBuildCount)
  }

  /**
   * `compute`'s job for `filters`, done by the kernel's bounded search as one
   * solve with a grid per filter, so the filters share the program, the floor
   * and the reports. Without pruning per filter, the kernel's bounds do that.
   */
  async searchFilters(filters: readonly RequestFilter[]) {
    const started = performance.now()
    const index = (this.index ??= new FilterIndex(this.arts))
    const grids = filters
      .map((filter) =>
        allArtifactSlotKeys.map((slot) => index.indices(slot, filter[slot]))
      )
      .filter((grid) => grid.every((pieces) => pieces.length))
    const searching = performance.now()
    this.add(this.stats.times, 'filter', searching - started)

    const oldMaxBuildCount = this.builds.length
    const count = { tested: 0, failed: 0, skipped: 0 }
    if (grids.length) await this.search(grids, count)
    this.stats.filters += filters.length
    this.stats.kernelFilters += filters.length
    const now = performance.now()
    this.add(this.stats.times, 'search', now - searching)
    this.stats.busyMs += now - started
    this.interimReport(count, this.builds.length > oldMaxBuildCount)
  }

  /**
   * `permute`'s job for `grids` (per grid, per slot, indices into `arts`), done
   * by the kernel's bounded search: it skips every block of builds that cannot
   * reach `threshold` or meet the constraints, and evaluates the rest. The
   * kernel sums stats in its own slot order, so the builds it keeps are scored
   * again by `precompute`, which every other build of the solve is scored by.
   *
   * Every `reportMs` it reports its counts and the best values so far, then lets
   * the worker handle its messages, so a `threshold` from the other workers
   * raises the floor of a search already under way.
   */
  private async search(
    grids: number[][][],
    count: { tested: number; failed: number; skipped: number }
  ) {
    const { min, topN, arts, nodes } = this
    const compute = (this.rescorer ??= precompute(
      nodes,
      arts.base,
      (f) => f.path[1],
      allArtifactSlotKeys.length as number
    ))
    const buffer = Array<ArtifactBuildData>(allArtifactSlotKeys.length)
    const rescore = (builds: readonly KernelBuild[]): SolverBuild[] =>
      builds.flatMap(({ i }) => {
        allArtifactSlotKeys.forEach((slot, s) => {
          buffer[s] = arts.values[slot][i[s]]
        })
        const values = compute(buffer)
        if (!min.every((m, k) => m <= values[k])) return []
        return [
          {
            value: values[min.length],
            artifactIds: buffer.map((x) => x.id).filter((id) => id),
          },
        ]
      })
    // what this filter has added to `count` so far
    const sent = { tested: 0, skipped: 0 }
    const add = (evaluated: number, covered: number) => {
      count.tested += evaluated - sent.tested
      count.skipped += covered - evaluated - sent.skipped
      sent.tested = evaluated
      sent.skipped = covered - evaluated
    }

    const channel = new MessageChannel()
    try {
      const result = await solveKernelAsync(
        {
          nodes,
          minimum: [...min, Number.NEGATIVE_INFINITY],
          arts,
          grids,
          topN,
          floor: this.threshold,
          // once another filter has set a threshold, the climb rarely beats it
          seed: this.threshold === Number.NEGATIVE_INFINITY,
        },
        {
          interval: this.reportMs,
          progress: ({ covered, evaluated, top }) => {
            const t0 = performance.now()
            add(evaluated, covered)
            // the builds of earlier filters and this one's so far: distinct
            // builds, so their N-th value is one N builds reach
            const buildValues = [
              ...this.builds.map((b) => b.value),
              ...rescore(top).map((b) => b.value),
            ]
              .sort((a, b) => b - a)
              .slice(0, topN)
            this.callback({ resultType: 'interim', buildValues, ...count })
            this.stats.reports++
            count.tested = 0
            count.failed = 0
            count.skipped = 0
            this.add(this.stats.times, 'kernel.report', performance.now() - t0)
          },
          // a message on a channel is a task like the worker's own messages, so
          // those queued before it run first; `setTimeout(0)` would too, but is
          // clamped to 4 ms once nested
          pause: () => {
            const t0 = performance.now()
            return new Promise<void>((resolve) => {
              channel.port1.onmessage = () => {
                this.add(
                  this.stats.times,
                  'kernel.pause',
                  performance.now() - t0
                )
                resolve()
              }
              channel.port2.postMessage(undefined)
            })
          },
          floor: () => this.threshold,
        }
      )
      const t0 = performance.now()
      for (const build of rescore(result.builds))
        if (build.value >= this.threshold) this.builds.push(build)
      add(result.evaluated, result.buildsCount)
      const { seedMs, walkMs, ...counts } = result.stages
      const times = this.stats.times
      this.add(times, 'kernel.prepare', result.ms - seedMs - walkMs)
      this.add(times, 'kernel.seed', seedMs)
      this.add(times, 'kernel.walk', walkMs)
      this.add(times, 'kernel.rescore', performance.now() - t0)
      for (const [key, n] of Object.entries(counts))
        this.add(this.stats.counts, key, n)
      this.add(this.stats.counts, 'evaluated', result.evaluated)
      this.add(this.stats.counts, 'builds', result.buildsCount)
    } finally {
      channel.port1.close()
    }
  }

  refresh(force: boolean): void {
    const { topN } = this
    if (Object.keys(this.plotData ?? {}).length >= 100000)
      this.plotData = mergePlot([this.plotData!])

    if (this.builds.length >= 1000 || force) {
      this.builds = this.builds.sort(compareBuilds).slice(0, topN)
      this.buildValues = this.builds.map((x) => x.value)
      this.threshold = Math.max(
        this.threshold,
        this.buildValues[topN - 1] ?? Number.NEGATIVE_INFINITY
      )
    }
  }
  interimReport(
    count: { tested: number; failed: number; skipped: number },
    forced = false
  ) {
    this.refresh(forced)
    this.callback({
      resultType: 'interim',
      buildValues: this.buildValues,
      ...count,
    })
    this.buildValues = undefined
    count.tested = 0
    count.failed = 0
    count.skipped = 0
  }
}
