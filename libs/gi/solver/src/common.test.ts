import { cartesian, objKeyMap } from '@genshin-optimizer/common/util'
import {
  type ArtifactSetKey,
  type ArtifactSlotKey,
  allArtifactSlotKeys,
} from '@genshin-optimizer/gi/consts'
import type { ArtSetExclusion } from '@genshin-optimizer/gi/db'
import type { OptNode } from '@genshin-optimizer/gi/wr'
import {
  dynRead,
  precompute,
  prod,
  sum,
  threshold,
} from '@genshin-optimizer/gi/wr'
import type {
  ArtifactBuildData,
  ArtifactsBySlot,
  RequestFilter,
} from './common'
import {
  artSetPerm,
  countBuilds,
  exclusionToAllowed,
  FilterIndex,
  filterArts,
  mergePlot,
  pruneAll,
} from './common'

function* allCombinations(
  sets: Record<ArtifactSlotKey, Iterable<ArtifactSetKey>>
): Iterable<Record<ArtifactSlotKey, ArtifactSetKey>> {
  for (const flower of sets.flower)
    for (const circlet of sets.circlet)
      for (const goblet of sets.goblet)
        for (const plume of sets.plume)
          for (const sands of sets.sands)
            yield { flower, circlet, goblet, plume, sands }
}

describe('common.ts', () => {
  test('mergePlot merges Map plot data', () => {
    const low = { value: 10, plot: 2, artifactIds: ['low'] }
    const high = { value: 20, plot: 2, artifactIds: ['high'] }
    const other = { value: 30, plot: 3, artifactIds: ['other'] }
    const result = mergePlot([
      new Map([
        [2, low],
        [3, other],
      ]),
      new Map([[2, high]]),
    ])

    expect(result).toEqual(
      new Map([
        [2, high],
        [3, other],
      ])
    )
  })

  const exclusions: Record<string, ArtSetExclusion> = {
    'no rainbows': {
      Adventurer: [2, 4],
      ArchaicPetra: [4],
      Berserker: [2, 4],
      rainbow: [2, 4],
    },
    // every set at most one piece, but two that may also be a 4-piece: one
    // permutation per assignment of sets to slots
    'rainbows of single pieces': {
      Adventurer: [2, 4],
      ArchaicPetra: [2],
      Berserker: [2, 4],
      BloodstainedChivalry: [2],
    },
    'a 2-piece or rainbows': {
      Adventurer: [4],
      ArchaicPetra: [2, 4],
      rainbow: [4],
    },
  }
  describe.each(
    Object.entries(exclusions)
  )('artSetPerm should handle %s', (_, filter) => {
    const artSets: Set<ArtifactSetKey> = new Set([
      'Adventurer',
      'ArchaicPetra',
      'Berserker',
      'BloodstainedChivalry',
    ])
    const perm = [...artSetPerm(filter, artSets)],
      allowedRainbows = exclusionToAllowed(filter.rainbow)

    for (const combination of allCombinations(
      objKeyMap(allArtifactSlotKeys, (_) => artSets)
    )) {
      let shouldMatch = true,
        rainbowCount = 0
      for (const key of new Set([
        ...Object.keys(filter),
        ...Object.values(combination),
      ])) {
        const allowed = exclusionToAllowed(filter[key as keyof typeof filter])
        const count = Object.values(combination).filter((x) => x === key).length
        if (count === 1) rainbowCount++
        if (!allowed.has(count)) shouldMatch = false
      }
      if (!allowedRainbows.has(rainbowCount)) shouldMatch = false
      const matchCount = perm.filter((filters) =>
        allArtifactSlotKeys.every((slot) => {
          const art = combination[slot]
          const filter = filters[slot]
          switch (filter.kind) {
            case 'id':
              throw new Error('ID filter in artSetPerm')
            case 'required':
              return filter.sets.has(art)
            case 'exclude':
              return !filter.sets.has(art)
          }
        })
      ).length

      test(`Set ${Object.values(combination)}`, () => {
        expect(matchCount).toEqual(shouldMatch ? 1 : 0)
      })
    }
  })

  function testFormulasEqual(
    f1: { nodes: OptNode[]; arts: ArtifactsBySlot },
    f2: { nodes: OptNode[]; arts: ArtifactsBySlot }
  ) {
    const compute1 = precompute(f1.nodes, f1.arts.base, (f) => f.path[1], 5)
    const compute2 = precompute(f2.nodes, f2.arts.base, (f) => f.path[1], 5)
    const truth = cartesian(
      ...allArtifactSlotKeys.map((slot) => f1.arts.values[slot])
    ).map((aa) => compute1(aa as any))
    const test = cartesian(
      ...allArtifactSlotKeys.map((slot) => f2.arts.values[slot])
    ).map((aa) => compute2(aa as any))

    truth.forEach((trut, i) =>
      trut.forEach((tru, j) => expect(tru).toBeCloseTo(test[i][j]))
    )
  }

  describe('reaffine', () => {
    const arts: ArtifactsBySlot = {
      base: { atk: 10, atk_: 0.01, glad: 0, clam: 0 },
      values: objKeyMap(
        allArtifactSlotKeys,
        () =>
          [
            { id: '', values: { atk: 1, glad: 1 } },
            { id: '', values: { atk_: 1, clam: 1 } },
          ] as ArtifactBuildData[]
      ),
    }
    test('basic', () => {
      const node = sum(1, dynRead('atk'), prod(1500, dynRead('atk_')))
      const z = pruneAll(
        [node],
        [Number.NEGATIVE_INFINITY],
        arts,
        5,
        {},
        { reaffine: true }
      )

      expect(z.nodes[0].operation).toEqual('read')
      expect(Object.keys(z.arts.base).length).toEqual(1)

      testFormulasEqual({ nodes: [node], arts }, z)
    })
    test('partial', () => {
      const node = sum(
        1,
        dynRead('atk'),
        prod(1500, dynRead('atk_')),
        threshold(dynRead('glad'), 2, 0.18, 0)
      )
      const z = pruneAll(
        [node],
        [Number.NEGATIVE_INFINITY],
        arts,
        5,
        {},
        { reaffine: true }
      )

      expect(Object.keys(z.arts.base).length).toEqual(2)
      testFormulasEqual({ nodes: [node], arts }, z)
    })
  })
})

describe('FilterIndex', () => {
  const sets = ['Adventurer', 'ArchaicPetra', 'Berserker'] as const
  const arts: ArtifactsBySlot = {
    base: {},
    values: objKeyMap(allArtifactSlotKeys, (slot) =>
      [...Array(7).keys()].map((i) => ({
        id: `${slot}${i}`,
        // one piece without a set
        set: i === 6 ? undefined : sets[(i * 5) % 3],
        values: {},
      }))
    ),
  }
  const index = new FilterIndex(arts)
  const kinds: RequestFilter[ArtifactSlotKey][] = [
    { kind: 'exclude', sets: new Set() },
    { kind: 'exclude', sets: new Set(['Adventurer']) },
    { kind: 'required', sets: new Set(['ArchaicPetra']) },
    { kind: 'required', sets: new Set(['Berserker', 'Adventurer']) },
    { kind: 'id', ids: new Set(['flower2', 'plume3', 'sands0', 'goblet6']) },
  ]
  test.each(
    kinds.map((f, i) => [i, f] as const)
  )('agrees with filterArts on filter %i', (_, f) => {
    const filter = objKeyMap(allArtifactSlotKeys, () => f) as RequestFilter
    const want = filterArts(arts, filter)
    for (const slot of allArtifactSlotKeys)
      expect(
        index.indices(slot, f).map((i) => arts.values[slot][i].id)
      ).toEqual(want.values[slot].map((a) => a.id))
    expect(index.count(filter)).toBe(countBuilds(want))
  })
})
