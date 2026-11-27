import { mergeBuilds } from '../common.js'

describe('mergeBuilds', () => {
  it('keeps the same tied builds whichever worker reported them first', () => {
    const best = { value: 3, artifactIds: ['f1', 'p1'] }
    const tieA = { value: 2, artifactIds: ['p2', 'f1'] }
    const tieB = { value: 2, artifactIds: ['f2', 'p1'] }
    const worse = { value: 1, artifactIds: ['f3', 'p3'] }
    const one = mergeBuilds(
      [
        [best, tieA],
        [tieB, worse],
      ],
      2
    )
    const other = mergeBuilds(
      [
        [tieB, worse],
        [best, tieA],
      ],
      2
    )
    expect(one).toEqual(other)
    // ids compare sorted: "f1,p2" before "f2,p1"
    expect(one).toEqual([best, tieA])
  })
})
