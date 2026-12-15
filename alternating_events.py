"""Exact sparse summaries of pairwise order in streams of integer vectors."""

from collections.abc import Iterable, Mapping

Sparse = Mapping[int, int] | Iterable[tuple[int, int]]


class AlternatingSummary:
    """Accumulate sum_{s<t}(v_s v_t^T - v_t v_s^T) without retaining events."""

    def __init__(self, dimension: int) -> None:
        if type(dimension) is not int or dimension < 0:
            raise ValueError("dimension must be a nonnegative integer")
        self._dimension = dimension
        self._total: dict[int, int] = {}
        self._upper: dict[tuple[int, int], int] = {}

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def total(self) -> dict[int, int]:
        """Return a copy of the nonzero coordinate totals."""
        return self._total.copy()

    @property
    def upper(self) -> dict[tuple[int, int], int]:
        """Return the nonzero entries above the diagonal as a copy."""
        return self._upper.copy()

    @staticmethod
    def _add(target: dict, key, value: int) -> None:
        new = target.get(key, 0) + value
        if new:
            target[key] = new
        else:
            target.pop(key, None)

    def _validate_index(self, coordinate: int) -> None:
        if type(coordinate) is not int or not 0 <= coordinate < self.dimension:
            raise ValueError("coordinate out of range")

    def _cross(self, v: dict[int, int], w: dict[int, int]) -> None:
        if not w:
            return
        for i, a in v.items():
            for j, b in w.items():
                if i < j:
                    self._add(self._upper, (i, j), a*b)
                elif j < i:
                    self._add(self._upper, (j, i), -a*b)

    def push(self, event: Sparse) -> None:
        """Append one event. Repeated coordinates sum. Invalid events do not mutate."""
        current: dict[int, int] = {}
        items = event.items() if isinstance(event, Mapping) else event
        for i, a in items:
            self._validate_index(i)
            if type(a) is not int:
                raise TypeError("weight must be an integer")
            self._add(current, i, a)
        self._cross(self._total, current)
        for i, a in current.items():
            self._add(self._total, i, a)

    def merged(self, later: "AlternatingSummary") -> "AlternatingSummary":
        """Summarize self followed by later. Neither input is modified."""
        if not isinstance(later, AlternatingSummary):
            raise TypeError("later must be an AlternatingSummary")
        if self.dimension != later.dimension:
            raise ValueError("dimension mismatch")
        result = AlternatingSummary(self.dimension)
        result._total = self._total.copy()
        result._upper = self._upper.copy()
        for k, v in later._upper.items():
            self._add(result._upper, k, v)
        result._cross(self._total, later._total)
        for k, v in later._total.items():
            self._add(result._total, k, v)
        return result

    def entry(self, i: int, j: int) -> int:
        """Return a matrix entry, including its sign below the diagonal."""
        self._validate_index(i)
        self._validate_index(j)
        if i > j:
            return -self._upper.get((j, i), 0)
        if i < j:
            return self._upper.get((i, j), 0)
        return 0
