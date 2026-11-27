/**
 * What every pass in the kernel shares: the lane count and `res`, the one
 * non-linear function of the formula library. Kept in a module of its own so the
 * passes can import them without importing each other (`codegen.ts` builds the
 * generated form of `bounds.ts` and `evaluate.ts`, which in turn call into it).
 */

/** Builds evaluated per pass; every op runs once per batch, at every lane. */
export const LANES = 128

/** `res` from `allOperations`: non-linear but piecewise monotone. */
export function resFn(res: number): number {
  if (res < 0) {
    return 1 - res / 2
  }
  if (res >= 0.75) {
    return 1 / (res * 4 + 1)
  }
  return 1 - res
}
