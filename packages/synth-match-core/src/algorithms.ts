export interface DX7Algorithm {
  readonly id: number; // 1..32
  readonly carriers: readonly number[]; // 1..6
  readonly modulators: readonly (readonly [number, number])[]; // [src, dst], src > dst
  readonly feedbackSrc: number; // 1..6
  readonly feedbackDst: number; // 1..6
}

export const DX7_ALGORITHMS: readonly DX7Algorithm[] = [
  { id: 1, carriers: [1, 3], modulators: [[6, 5], [5, 4], [4, 3], [2, 1]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 2, carriers: [1, 3], modulators: [[6, 5], [5, 4], [4, 3], [2, 1]], feedbackSrc: 2, feedbackDst: 2 },
  { id: 3, carriers: [1, 4], modulators: [[6, 5], [5, 4], [3, 2], [2, 1]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 4, carriers: [1, 4], modulators: [[6, 5], [5, 4], [3, 2], [2, 1]], feedbackSrc: 4, feedbackDst: 6 },
  { id: 5, carriers: [1, 3, 5], modulators: [[6, 5], [4, 3], [2, 1]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 6, carriers: [1, 3, 5], modulators: [[6, 5], [4, 3], [2, 1]], feedbackSrc: 5, feedbackDst: 6 },
  { id: 7, carriers: [1, 3], modulators: [[6, 5], [5, 3], [4, 3], [2, 1]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 8, carriers: [1, 3], modulators: [[6, 5], [5, 3], [4, 3], [2, 1]], feedbackSrc: 4, feedbackDst: 4 },
  { id: 9, carriers: [1, 3], modulators: [[6, 5], [5, 3], [4, 3], [2, 1]], feedbackSrc: 2, feedbackDst: 2 },
  { id: 10, carriers: [1, 4], modulators: [[6, 4], [5, 4], [3, 2], [2, 1]], feedbackSrc: 3, feedbackDst: 3 },
  { id: 11, carriers: [1, 4], modulators: [[6, 4], [5, 4], [3, 2], [2, 1]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 12, carriers: [1, 3], modulators: [[6, 3], [5, 3], [4, 3], [2, 1]], feedbackSrc: 2, feedbackDst: 2 },
  { id: 13, carriers: [1, 3], modulators: [[6, 3], [5, 3], [4, 3], [2, 1]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 14, carriers: [1, 3], modulators: [[6, 4], [5, 4], [4, 3], [2, 1]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 15, carriers: [1, 3], modulators: [[6, 4], [5, 4], [4, 3], [2, 1]], feedbackSrc: 2, feedbackDst: 2 },
  { id: 16, carriers: [1], modulators: [[6, 5], [5, 1], [4, 3], [3, 1], [2, 1]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 17, carriers: [1], modulators: [[6, 5], [5, 1], [4, 3], [3, 1], [2, 1]], feedbackSrc: 2, feedbackDst: 2 },
  { id: 18, carriers: [1], modulators: [[6, 5], [5, 4], [4, 1], [3, 1], [2, 1]], feedbackSrc: 3, feedbackDst: 3 },
  { id: 19, carriers: [1, 4, 5], modulators: [[6, 5], [6, 4], [3, 2], [2, 1]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 20, carriers: [1, 2, 4], modulators: [[6, 4], [5, 4], [3, 2], [3, 1]], feedbackSrc: 3, feedbackDst: 3 },
  { id: 21, carriers: [1, 2, 4, 5], modulators: [[6, 5], [6, 4], [3, 2], [3, 1]], feedbackSrc: 3, feedbackDst: 3 },
  { id: 22, carriers: [1, 3, 4, 5], modulators: [[6, 5], [6, 4], [6, 3], [2, 1]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 23, carriers: [1, 2, 4, 5], modulators: [[6, 5], [6, 4], [3, 2]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 24, carriers: [1, 2, 3, 4, 5], modulators: [[6, 5], [6, 4], [6, 3]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 25, carriers: [1, 2, 3, 4, 5], modulators: [[6, 5], [6, 4]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 26, carriers: [1, 2, 4], modulators: [[6, 4], [5, 4], [3, 2]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 27, carriers: [1, 2, 4], modulators: [[6, 4], [5, 4], [3, 2]], feedbackSrc: 3, feedbackDst: 3 },
  { id: 28, carriers: [1, 3, 6], modulators: [[5, 4], [4, 3], [2, 1]], feedbackSrc: 5, feedbackDst: 5 },
  { id: 29, carriers: [1, 2, 3, 5], modulators: [[6, 5], [4, 3]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 30, carriers: [1, 2, 3, 6], modulators: [[5, 4], [4, 3]], feedbackSrc: 5, feedbackDst: 5 },
  { id: 31, carriers: [1, 2, 3, 4, 5], modulators: [[6, 5]], feedbackSrc: 6, feedbackDst: 6 },
  { id: 32, carriers: [1, 2, 3, 4, 5, 6], modulators: [], feedbackSrc: 6, feedbackDst: 6 },
];

export function getAlgorithm(algorithmId: number): DX7Algorithm {
  if (!Number.isInteger(algorithmId) || algorithmId < 1 || algorithmId > 32) {
    throw new RangeError(`DX7 algorithm must be in 1..32, got ${algorithmId}`);
  }
  return DX7_ALGORITHMS[algorithmId - 1];
}

export function modulatorsForOperator(alg: DX7Algorithm): Record<number, number[]> {
  const incoming: Record<number, number[]> = { 1: [], 2: [], 3: [], 4: [], 5: [], 6: [] };
  for (const [src, dst] of alg.modulators) {
    incoming[dst].push(src);
  }
  return incoming;
}
