"""Deselect synced tests that need upstream modules this package does not ship."""

import pytest

# kda_hill is the upstream kernel hill-climb harness; serving never imports it.
UNSHIPPED_TESTS = frozenset(
    {"tests/synced/test_kda_served.py::test_the_harness_served_commit_tile_matches_the_kernels"}
)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    kept = [i for i in items if i.nodeid not in UNSHIPPED_TESTS]
    if len(kept) != len(items):
        config.hook.pytest_deselected(items=[i for i in items if i.nodeid in UNSHIPPED_TESTS])
        items[:] = kept
