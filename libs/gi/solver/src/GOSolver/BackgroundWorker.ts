import { assertUnreachable } from '@genshin-optimizer/common/util'
import type { RequestFilter } from '../common.js'
import { artSetPerm, FilterIndex, filterFeasiblePerm } from '../common.js'
import type { WorkerCommand, WorkerResult } from '../type.js'
import { BNBSplitWorker } from './BNBSplitWorker/index.js'
import { ComputeWorker } from './ComputeWorker.js'
import { DefaultSplitWorker } from './DefaultSplitWorker.js'
import { nextTask } from './nextTask.js'

declare function postMessage(command: WorkerCommand | WorkerResult): void

let splitWorker: SplitWorker, computeWorker: ComputeWorker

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
      const { builds, plotData } = computeWorker
      postMessage({ resultType: 'finalize', builds, plotData })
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
      // With the kernel, permutations that need no split go out in batches, one
      // kernel solve per batch. An exclusion that allows rainbows can yield
      // hundreds of thousands of small permutations, and sending each as its
      // own filter costs more than searching it. Batches of a quarter of
      // `maxIterateSize` keep the last ones small enough to balance the workers.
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
      // The kernel bounds inside each filter, and the LP split takes longer to
      // produce a filter than the kernel takes to search one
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
