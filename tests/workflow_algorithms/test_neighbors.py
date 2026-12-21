from dataclasses import replace
from uuid import UUID

import pytest

from app.schemas.workflow import ContextOptions
from app.services.workflow.algorithms.neighbors import ChunkKey, Scope, plan_neighbors

SCOPE = Scope(*(UUID(int=i) for i in range(1, 5)))


def key(n, scope=SCOPE):
    return ChunkKey(scope, n, UUID(int=n + 100))


def test_boundaries_and_empty():
    assert plan_neighbors([], {}) == ()
    head, tail = plan_neighbors([key(9), key(0)], {SCOPE: 10})
    assert (head.first, head.last, head.expanded) == (0, 1, (1,))
    assert (tail.first, tail.last, tail.expanded) == (8, 9, (8,))
    assert head.hits == ((2, key(0)),) and tail.hits == ((1, key(9)),)
    assert plan_neighbors([key(0)], {SCOPE: 1})[0].expanded == ()


def test_overlapping_and_touching_windows():
    plan = plan_neighbors([key(3), key(1), key(1), key(6)], {SCOPE: 7})
    assert len(plan) == 1
    assert (plan[0].first, plan[0].last) == (0, 6)
    assert plan[0].expanded == (0, 2, 4, 5)
    assert dict(plan[0].hits) == {1: key(3), 2: key(1), 3: key(6)}


@pytest.mark.parametrize("field", ["document_id", "source_version_id", "markdown_id", "build_id"])
def test_scope_isolation(field):
    other = replace(SCOPE, **{field: UUID(int=77)})
    plan = plan_neighbors([key(0), key(0, other)], {SCOPE: 2, other: 4}, ContextOptions(after=3))
    assert {w.scope: w.last for w in plan} == {SCOPE: 1, other: 3}


@pytest.mark.parametrize("before,after", [(0, 0), (3, 0), (0, 3), (3, 3)])
def test_limits_and_disable(before, after):
    config = ContextOptions(before=before, after=after)
    w, = plan_neighbors([key(4)], {SCOPE: 9}, config)
    assert (w.first, w.last) == (4 - before, 4 + after)
    w, = plan_neighbors([key(4)], {SCOPE: 9}, ContextOptions(neighbors=False))
    assert w.first == w.last == 4
    with pytest.raises(ValueError):
        ContextOptions(after=4)
    with pytest.raises(ValueError):
        ContextOptions(before=-1)


def test_missing_sizes_and_inconsistent_identity():
    for sizes in ({}, {SCOPE: 1}, {SCOPE: True}):
        with pytest.raises(ValueError):
            plan_neighbors([key(1)], sizes)
    for bad in (replace(key(1), seq=2), replace(key(1), chunk_id=UUID(int=123))):
        with pytest.raises(ValueError):
            plan_neighbors([key(1), bad], {SCOPE: 3})
