/**
 * A bounded search for the top N builds, used by `ComputeWorker` in place of
 * enumerating every build of a filter. The formula graph is lowered to flat
 * ops (`program.ts`), interval bounds over the same ops (`bounds.ts`, `ivl.ts`)
 * skip every block of the space that cannot reach the floor, and the rest is
 * evaluated 128 builds at a time (`evaluate.ts`, `codegen.ts`).
 */
export type { Interval } from './bounds.js'
export {
  bound,
  boundInterpreted,
  hopeless,
  makeInterval,
  setKeyRange,
} from './bounds.js'
export { kernelOptions } from './codegen.js'
export { evalInterpreted, Lanes } from './evaluate.js'
export type { Column, Grid, KeyRange } from './grid.js'
export { PLUME, prepareGrid, SANDS, SLOT_ORDER } from './grid.js'
export { LANES, resFn } from './ops.js'
export type { KernelHooks, KernelInput, KernelProgress } from './prepare.js'
export { prepareKernel, solveKernel, solveKernelAsync } from './prepare.js'
export type { Program } from './program.js'
export { compileProgram } from './program.js'
export { seedBound } from './seed.js'
export type { KernelBuild, KernelResult } from './solve.js'
export { resultOf, Solve } from './solve.js'
