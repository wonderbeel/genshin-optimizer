import { assertUnreachable } from '@genshin-optimizer/common/util'
import type { RequestFilter } from '../common.js'
import { artSetPerm, FilterIndex, filterFeasiblePerm } from '../common.js'
import type { WorkerCommand, WorkerResult } from '../type.js'
import { BNBSplitWorker } from './BNBSplitWorker/index.js'
import { ComputeWorker } from './ComputeWorker.js'
import { DefaultSplitWorker } from './DefaultSplitWorker.js'

declare function postMessage(command: WorkerCommand | WorkerResult): void

let splitWorker: SplitWorker, computeWorker: ComputeWorker

/** Resolve on the next task, after the messages already queued for this worker. */
const tasks = new MessageChannel()
function nextTask(): Promise<void> {
  return new Promise((resolve) => {
    tasks.port1.onmessage = () => resolve()
    tasks.port2.postMessage(undefined)
  })
}

async function handleEvent(e: MessageEvent<WorkerCommand>): Promise<void> {
  const { data } = e,
    { command } = data
  switch (command) {
    case 'split':
      for (const filter of splitWorker.split(
        data.filter,
        data.maxIterateSize
      )) {
        postMessage({ command: 'iterate', filter })
        // Suspend here in case a `threshold` is sent over
        //
        // Make sure to use task-based mechanisms so that this function suspends
        // until the next event loop. If we instead use microtask-based ones such
        // as `Promise.resolved`, the suspension will not be long enough.
        // `setTimeout` is clamped to 4 ms once nested, which adds up to seconds
        // when a split yields hundreds of filters.
        await nextTask()
      }
      break
    case 'iterate':
      await computeWorker.compute(data.filter)
      break
    case 'search':
      await computeWorker.searchFilters(data.filters)
      break
    case 'threshold': {
      splitWorker.setThreshold(data.threshold)
      computeWorker.setThreshold(data.threshold)
      return // This is a fire-and-forget command
    }
    case 'finalize': {
      computeWorker.refresh(true)
      const { builds, plotData, stats } = computeWorker
      postMessage({ resultType: 'finalize', builds, plotData, stats })
      break
    }
    case 'count': {
      const { exclusion, maxIterateSize } = data,
        arts = computeWorker.arts
      const perms = filterFeasiblePerm(
        artSetPerm(
          exclusion,
          new Set(
            Object.values(arts.values).flatMap((x) => x.map((x) => x.set!))
          )
        ),
        arts
      )
      const index = new FilterIndex(arts)
      let count = 0
      // With the kernel, the permutations small enough not to need a split go
      // out in batches, one kernel solve each: an exclusion that allows
      // rainbows yields hundreds of thousands of permutations of a few thousand
      // builds, and as one filter each, the messages through the main thread
      // and the per-filter setup took longer than the search. A batch is a
      // quarter of `maxIterateSize`, so the last ones even out the workers.
      const batchSize = maxIterateSize / 4
      let batch: RequestFilter[] = []
      let batchCount = 0
      const flush = () => {
        if (batch.length) postMessage({ command: 'search', filters: batch })
        batch = []
        batchCount = 0
      }
      for (const filter of perms) {
        const builds = index.count(filter)
        count += builds
        if (!computeWorker.kernel || builds > maxIterateSize) {
          postMessage({ command: 'split', filter, maxIterateSize })
          continue
        }
        if (!builds) continue
        batch.push(filter)
        batchCount += builds
        if (batchCount >= batchSize) flush()
      }
      flush()
      postMessage({ resultType: 'count', count })
      break
    }
    case 'setup':
      // the kernel bounds inside each filter; the LP split costs more per filter
      // than the kernel takes to search one
      if (data.kernel)
        splitWorker = new DefaultSplitWorker(data, (x) => postMessage(x))
      else
        try {
          splitWorker = new BNBSplitWorker(data, (x) => postMessage(x))
        } catch {
          splitWorker = new DefaultSplitWorker(data, (x) => postMessage(x))
        }
      computeWorker = new ComputeWorker(data, (x) => postMessage(x))
      break
    default:
      assertUnreachable(command)
  }
  postMessage({ resultType: 'done' })
}
onmessage = async (e: MessageEvent<WorkerCommand>) => {
  try {
    await handleEvent(e)
  } catch (e) {
    postMessage({ resultType: 'err', message: (e as any).message })
  }
}

export interface SplitWorker {
  split(filter: RequestFilter, minCount: number): Iterable<RequestFilter>
  setThreshold(newThreshold: number): void
}
