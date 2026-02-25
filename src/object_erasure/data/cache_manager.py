from __future__ import annotations

from collections import OrderedDict
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class LRUCache(Generic[T]):
    """Small in-memory cache for large array/tensor objects."""

    def __init__(self, max_items: int = 4) -> None:
        if max_items < 1:
            raise ValueError("max_items must be >= 1")
        self.max_items = max_items
        self._store: OrderedDict[str, T] = OrderedDict()

    def get_or_load(self, key: str, loader: Callable[[], T]) -> T:
        if key in self._store:
            self._store.move_to_end(key)
            return self._store[key]

        value = loader()
        self._store[key] = value
        self._store.move_to_end(key)

        if len(self._store) > self.max_items:
            self._store.popitem(last=False)

        return value

    def clear(self) -> None:
        self._store.clear()
