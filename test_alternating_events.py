import itertools
import random
import unittest

from alternating_events import AlternatingSummary


def build(events, n):
    result = AlternatingSummary(n)
    for v in events:
        result.push((i, a) for i, a in enumerate(v) if a)
    return result


def inspect(summary):
    return summary.total, summary.upper


def pairwise(events, n):
    totals = {i: sum(v[i] for v in events) for i in range(n)}
    upper = {(i, j): sum(x[i]*y[j] - y[i]*x[j] for x, y in itertools.combinations(events, 2))
             for i in range(n) for j in range(i+1, n)}
    return ({i:x for i,x in totals.items() if x}, {k:x for k,x in upper.items() if x})


class SummaryTest(unittest.TestCase):
    def test_order_and_repeat(self):
        a = AlternatingSummary(4)
        a.push([(0, 17), (0, -15), (2, 1), (2, -1)])
        a.push({3: 3})
        self.assertEqual(a.total, {0: 2, 3: 3})
        self.assertEqual(a.upper, {(0, 3): 6})
        self.assertEqual(a.entry(3, 0), -6)
        self.assertEqual(a.entry(2, 2), 0)

    def test_empty_cancellation_and_integer_size(self):
        a = AlternatingSummary(0)
        a.push({})
        self.assertEqual(inspect(a.merged(a)), ({}, {}))
        v = 1 << 2000
        b = build([(v, 0), (0, v), (-v, 0), (0, -v)], 2)
        self.assertEqual(b.total, {})
        self.assertEqual(b.entry(0, 1), 2*v*v)

    def test_validation_and_copy(self):
        a = AlternatingSummary(2)
        a.push({0: 1})
        for event, err in [([(1, 2), (2, 3)], ValueError), ([(1, 2), (0, 0.5)], TypeError)]:
            with self.assertRaises(err):
                a.push(event)
        self.assertEqual(inspect(a), ({0: 1}, {}))
        a.total.clear()
        self.assertEqual(a.total, {0: 1})
        with self.assertRaises(ValueError):
            a.merged(AlternatingSummary(3))
        with self.assertRaises(ValueError):
            a.entry(-1, 0)

    def test_random_reference_chunks_and_reverse(self):
        rng = random.Random(100590)
        for _ in range(2400):
            n = rng.randrange(9)
            events = [tuple(rng.randint(-12, 12) if rng.randrange(3) == 0 else 0 for _ in range(n))
                      for _ in range(rng.randrange(20))]
            expected = pairwise(events, n)
            a = build(events, n)
            self.assertEqual(inspect(a), expected)
            self.assertEqual(inspect(build(list(reversed(events)), n)),
                             (expected[0], {k:-x for k,x in expected[1].items()}))
            i, j = sorted(rng.randrange(len(events)+1) for _ in range(2))
            p, q, r = map(lambda e: build(e, n), [events[:i], events[i:j], events[j:]])
            originals = list(map(inspect, (p, q, r)))
            self.assertEqual(inspect(p.merged(q).merged(r)), expected)
            self.assertEqual(inspect(p.merged(q.merged(r))), expected)
            self.assertEqual(list(map(inspect, (p, q, r))), originals)


if __name__ == '__main__':
    unittest.main()
