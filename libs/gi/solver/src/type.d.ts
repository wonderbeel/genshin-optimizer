import type { ArtSetExclusion } from '@genshin-optimizer/gi/db'
import type { OptNode } from '@genshin-optimizer/gi/wr'
import type {
  ArtifactsBySlot,
  PlotData,
  RequestFilter,
  SolverBuild,
} from './common'

export type OptProblemInput = {
  arts: ArtifactsBySlot
  optimizationTarget: OptNode
  constraints: { value: OptNode; min: number }[]
  exclusion: ArtSetExclusion

  topN: number
  plotBase?: OptNode
}

export type WorkerCommand =
  | Setup
  | Split
  | Iterate
  | Search
  | Threshold
  | Finalize
  | Count
export type WorkerResult = Interim | CountResult | FinalizeResult | Done | Error

export interface Setup {
  command: 'setup'

  arts: ArtifactsBySlot

  optTarget: OptNode
  constraints: { value: OptNode; min: number }[]
  plotBase: OptNode | undefined
  topN: number
  /** search filters with the kernel instead of enumerating them */
  kernel?: boolean
  /** with the kernel: ms between progress reports inside a filter (default 100) */
  kernelReportMs?: number
}
export interface Split {
  command: 'split'
  filter: RequestFilter
  maxIterateSize: number
}
export interface Iterate {
  command: 'iterate'
  filter: RequestFilter
}
/** With the kernel: small filters searched together, as one kernel solve */
export interface Search {
  command: 'search'
  filters: RequestFilter[]
}
export interface Threshold {
  command: 'threshold'
  threshold: number
}
export interface Finalize {
  command: 'finalize'
}
export interface Count {
  command: 'count'
  exclusion: ArtSetExclusion
  maxIterateSize: number
}
export interface Done {
  resultType: 'done'
}
export interface Error {
  resultType: 'err'
  message: string
}
export interface CountResult {
  resultType: 'count'
  count: number
}
export interface FinalizeResult {
  resultType: 'finalize'
  builds: SolverBuild[]
  plotData?: PlotData | undefined
  stats?: WorkerStats
}
/** What one worker did in a solve, for `GOSolverOptions.log` */
export interface WorkerStats {
  filters: number
  kernelFilters: number
  /** time spent in `compute` */
  busyMs: number
  /** kernel progress reports sent from inside a filter */
  reports: number
  /** ms per stage of `compute`, summed over the filters */
  times: Record<string, number>
  /** kernel work counters, summed over the filters */
  counts: Record<string, number>
}
export interface Interim {
  resultType: 'interim'
  buildValues: number[] | undefined
  /** The number of builds since last report, including failed builds */
  tested: number
  /** The number of builds that does not meet the min-filter requirement since last report */
  failed: number
  skipped: number
}
