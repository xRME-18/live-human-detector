"""Append-only numpy buffer addressed by absolute index, whose head can be released once no rule needs it."""
from __future__ import annotations

import numpy as np

MIN_ROWS = 4096


class SlidingArray:
    """Rows [start, end) are kept; extend() appends at `end`, release_before() moves `start` forward. Storage is
    compacted when it grows, so it stays within about twice the kept rows (and MIN_ROWS)."""

    def __init__(self, shape_tail: tuple = (), dtype="float32"):
        self._data = np.zeros((MIN_ROWS, *shape_tail), dtype=dtype)
        self._first = 0          # absolute index of _data[0]
        self._used = 0           # rows of _data in use
        self.start = 0           # first absolute index still kept

    @property
    def end(self) -> int:
        return self._first + self._used

    @property
    def nbytes(self) -> int:
        return self._data.nbytes

    def extend(self, values) -> None:
        values = np.asarray(values, dtype=self._data.dtype)
        if values.shape[1:] != self._data.shape[1:]:
            raise ValueError(f"values of shape {values.shape} do not fit a buffer of rows {self._data.shape[1:]}")
        if self._used + len(values) > len(self._data):
            self._compact(len(values))
        self._data[self._used:self._used + len(values)] = values
        self._used += len(values)

    def view(self, start: int | None = None, stop: int | None = None) -> np.ndarray:
        """Rows [start, stop) by absolute index (default: everything kept); never copies."""
        start = self.start if start is None else start
        stop = self.end if stop is None else stop
        if start < self.start or stop > self.end or start > stop:
            raise ValueError(f"rows [{start}, {stop}) asked of a buffer keeping [{self.start}, {self.end})")
        return self._data[start - self._first:stop - self._first]

    def release_before(self, index: int) -> None:
        """Rows before `index` will not be read again."""
        self.start = max(self.start, min(index, self.end))

    def _compact(self, incoming: int) -> None:
        kept = self.end - self.start
        rows = max(MIN_ROWS, 2 * (kept + incoming))
        same_size = rows == len(self._data)
        data = self._data if same_size else np.zeros((rows, *self._data.shape[1:]), dtype=self._data.dtype)
        data[:kept] = self._data[self.start - self._first:self._used]
        self._data, self._first, self._used = data, self.start, kept
