/**
 * A bounded search for the top N builds, used by `ComputeWorker` in place of
 * enumerating every build of a filter. The formula graph is lowered to flat
 * ops (`program.ts`), interval bounds over the same ops (`bounds.ts`, `ivl.ts`)
 * skip every block of builds that cannot reach the floor, and the rest is
 * evaluated `LANES` builds at a time (`evaluate.ts`). The hot passes are
 * generated as JS functions per graph (`codegen.ts`).
 */
export type { KernelHooks, KernelInput, KernelProgress } from './prepare.js'
export { solveKernelAsync } from './prepare.js'
export type { KernelBuild, KernelResult } from './solve.js'
