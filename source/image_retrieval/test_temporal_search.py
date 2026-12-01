from itertools import combinations
import random
import unittest

from temporal_search import ordered_paths


class TemporalSearchTests(unittest.TestCase):
    def test_dp_matches_exhaustive_search_for_every_target_and_gap(self):
        rng = random.Random(32)
        ids = list('abcdefg')
        for count in range(2, 6):
            scores = [{frame: rng.randint(-8, 9) for frame in ids if rng.random() > .1}
                      for _ in range(count)]
            for target in range(count):
                for gap in (0, 1, 2, 3):
                    expected = {}
                    for indices in combinations(range(len(ids)), count):
                        if gap and any(b - a > gap for a, b in zip(indices, indices[1:])):
                            continue
                        path = [ids[i] for i in indices]
                        if any(i not in step for i, step in zip(path, scores)):
                            continue
                        score = sum(step[i] for i, step in zip(path, scores)) / count
                        expected[path[target]] = max(expected.get(path[target], float('-inf')), score)
                    actual = {}
                    for image, score, path in ordered_paths(ids, scores, target, gap):
                        self.assertEqual(path[target], image)
                        self.assertEqual(path, sorted(set(path)))
                        if gap:
                            self.assertTrue(all(ids.index(b) - ids.index(a) <= gap
                                                for a, b in zip(path, path[1:])))
                        self.assertAlmostEqual(score, sum(step[i] for i, step in zip(path, scores)) / count)
                        actual[image] = score
                    self.assertEqual(actual, expected)
