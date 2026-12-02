/**
 * Shared by every pass. A module of its own so `codegen.ts` and the passes it
 * generates (`bounds.ts`, `evaluate.ts`, `ivl.ts`) do not import each other.
 */

/** Builds evaluated per pass: every op runs once per batch, over every lane. */
export const LANES = 128

/** The unbounded range, which is what a NaN end turns a range into. */
export const ANY_LO = Number.NEGATIVE_INFINITY
export const ANY_HI = Number.POSITIVE_INFINITY

/**
 * Slack added to an upper bound before it is compared. Two f64 sums of the same
 * terms in a different order can differ by a few ulps, and a bound that is a few
 * ulps short would skip a block that holds a winning build.
 */
const PAD_REL = 1e-9
const PAD_ABS = 1e-12

/** The padded upper bound of a slot, as the search compares it. */
export function upper(hi: number): number {
  return Number.isFinite(hi) ? hi + Math.abs(hi) * PAD_REL + PAD_ABS : hi
}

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
