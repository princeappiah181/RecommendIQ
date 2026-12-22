"""Verify peak memory units across operating systems."""

from types import SimpleNamespace

import pytest

from src.features import resources


@pytest.mark.parametrize(
    ("platform_name", "raw_memory"),
    [
        ("linux", 512 * 1024),
        ("darwin", 512 * 1024**2),
    ],
)
def test_peak_memory_units(monkeypatch, platform_name, raw_memory):
    monkeypatch.setattr(
        resources,
        "sys",
        SimpleNamespace(platform=platform_name),
    )

    monkeypatch.setattr(
        resources,
        "resource",
        SimpleNamespace(
            RUSAGE_SELF=0,
            getrusage=lambda _: SimpleNamespace(ru_maxrss=raw_memory),
        ),
    )

    assert resources.peak_memory_mib() == pytest.approx(512.0)
