# Alternating event form

Compute an exact order-sensitive summary of a stream of sparse integer
vectors, without storing the events. For coordinates `i < j`, it adds all
earlier-`i`/later-`j` products and subtracts earlier-`j`/later-`i` products.
Reversing the stream negates the form. This is a signed order statistic;
it is not a covariance or a count of same-event coincidences.

```python
>>> from alternating_events import AlternatingSummary
>>> morning = AlternatingSummary(3)
>>> morning.push({0: 2})
>>> afternoon = AlternatingSummary(3)
>>> afternoon.push({2: 3})
>>> day = morning.merged(afternoon)
>>> day.total
{0: 2, 2: 3}
>>> day.entry(0, 2), day.entry(2, 0)
(6, -6)

```

The state is the coordinate total and sparse upper triangle. Appending
`v` adds the alternating outer product of the previous total and `v`.
Each cross-chunk contribution likewise depends only on the two chunk
totals, so `merged` is associative but order-sensitive. Keep chronological
order when merging parallel summaries. Updating from an event with
`s` nonzero coordinates and a total with `t` nonzero coordinates takes
`O(s*t + s)` expected dictionary operations after reading the event.
The state may grow to `O(d²)` entries in dimension `d`. All weights and
results use exact Python integers.

Python 3.10+; no third-party dependencies. Run
`python -m unittest -q` and `python -m doctest README.md`.
Licensed under MIT.
