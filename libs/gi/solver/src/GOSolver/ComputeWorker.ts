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
import type { Interim, Setup } from '../type.js'
import { nextTask } from './nextTask.js'

export class ComputeWorker {
  builds: SolverBuild[] = []
  buildValues: number[] | undefined = undefined
  plotData: PlotData | undefined
  threshold = Number.NEGATIVE_INFINITY
  topN: number
  min: number[]
  /** Search filters with the kernel instead of enumerating them; never with a plot */
  kernel: boolean
  /** With the kernel: ms between progress reports inside a filter */
  reportMs: number

  arts: ArtifactsBySlot
  nodes: OptNode[]
  private index: FilterIndex | undefined
  /** `nodes` over all of `arts`, to re-score the kernel's builds */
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
    this.kernel = kernel === true && !plotBase
    this.reportMs = kernelReportMs ?? 100
    this.arts = arts
    this.min = constraints.map((x) => x.min)
    this.topN = topN
    this.callback = callback
    this.nodes = constraints.map((x) => x.value)
    this.nodes.push(optTarget)
    if (plotBase) {
      this.plotData = new Map()
      this.nodes.push(plotBase)
    }
    this.nodes = optimize(this.nodes, {}, (_) => false)
  }

  setThreshold(newThreshold: number) {
    if (newThreshold > this.threshold) this.threshold = newThreshold
  }
  async compute(filter: RequestFilter) {
    if (this.kernel) return this.searchFilters([filter])
    const { min } = this
    let preArts = filterArts(this.arts, filter)
    const totalCount = countBuilds(preArts),
      oldMaxBuildCount = this.builds.length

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
    const arts = Object.values(preArts.values).sort(
      (a, b) => a.length - b.length
    )
    const compute = precompute(
      nodes,
      preArts.base,
      (f) => f.path[1],
      arts.length
    )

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
            const y = plotData.get(x)
            if (!y || y.value < value) {
              if (!build)
                build = {
                  value,
                  artifactIds: buffer.map((x) => x.id).filter((id) => id),
                }
              build.plot = x
              plotData.set(x, build)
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
    this.interimReport(count, this.builds.length > oldMaxBuildCount)
  }

  /**
   * `compute` for several filters at once: one kernel solve with a grid per
   * filter, so the filters share the compiled program, the floor and the
   * reports. There is no `pruneAll` per filter; the kernel's bounds cover it.
   */
  async searchFilters(filters: readonly RequestFilter[]) {
    const index = (this.index ??= new FilterIndex(this.arts))
    const grids = filters
      .map((filter) =>
        allArtifactSlotKeys.map((slot) => index.indices(slot, filter[slot]))
      )
      .filter((grid) => grid.every((pieces) => pieces.length))

    const oldMaxBuildCount = this.builds.length
    const count = { tested: 0, failed: 0, skipped: 0 }
    if (grids.length) await this.search(grids, count)
    this.interimReport(count, this.builds.length > oldMaxBuildCount)
  }

  /**
   * Search `grids` (per grid, per slot, indices into `arts.values[slot]`) with
   * the kernel. The kernel sums stats in its own slot order, so the builds it
   * keeps are re-scored with `precompute` to match the values of every other
   * build in the solve.
   *
   * Every `reportMs` it reports its counts and best values, then yields so a
   * `threshold` from the other workers can raise the floor mid-search.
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
    // the kernel reports running totals; `count` takes the increments
    const sent = { tested: 0, skipped: 0 }
    const add = (evaluated: number, covered: number) => {
      count.tested += evaluated - sent.tested
      count.skipped += covered - evaluated - sent.skipped
      sent.tested = evaluated
      sent.skipped = covered - evaluated
    }

    const tieKey = (i: readonly number[]) =>
      allArtifactSlotKeys
        .map((slot, s) => arts.values[slot][i[s]]!.id)
        .filter((id) => id)
        .sort()
        .join()
    const tieBreak = (a: readonly number[], b: readonly number[]) => {
      const x = tieKey(a)
      const y = tieKey(b)
      return x < y ? -1 : x > y ? 1 : 0
    }
    const result = await solveKernelAsync(
      {
        nodes,
        minimum: [...min, Number.NEGATIVE_INFINITY],
        arts,
        grids,
        topN,
        floor: this.threshold,
        // once a threshold is known, the seed climb rarely beats it
        seed: this.threshold === Number.NEGATIVE_INFINITY,
        tieBreak,
      },
      {
        interval: this.reportMs,
        progress: ({ covered, evaluated, top }) => {
          add(evaluated, covered)
          const buildValues = [
            ...this.builds.map((b) => b.value),
            ...rescore(top).map((b) => b.value),
          ]
            .sort((a, b) => b - a)
            .slice(0, topN)
          this.callback({ resultType: 'interim', buildValues, ...count })
          count.tested = 0
          count.failed = 0
          count.skipped = 0
        },
        pause: nextTask,
        floor: () => this.threshold,
      }
    )
    for (const build of rescore(result.builds))
      if (build.value >= this.threshold) this.builds.push(build)
    add(result.evaluated, result.buildsCount)
  }

  refresh(force: boolean): void {
    const { topN } = this
    if (this.plotData && this.plotData.size >= 100000)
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
