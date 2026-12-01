"""Cross-check the optional kernels against the Python structural model."""
import random
from unittest.mock import patch

import pytest

from opt3mf import section_scoring as scoring


def test_section_integration_is_exact_for_separate_components_and_refined_slabs():
    pytest.importorskip("opt3mf._section")
    rng = random.Random(42)
    groups = [[(tuple(rng.uniform(-3, 3) for _ in range(3)),
                tuple(rng.uniform(-3, 3) for _ in range(3)), rng.random(),
                (.2, .1, .3), (.003, .002, .005)) for _ in range(120)] for _ in range(3)]
    for axis in range(3):
        for start, step, count in [(-3, .2, 30), (.15, .05, 4)]:
            args = groups, axis, [d for d in range(3) if d != axis], start, step, count
            actual = scoring._section_bins(*args)
            with patch.object(scoring, "integrate", None):
                assert actual == scoring._section_bins(*args)


def _labels(roads):
    actual = scoring._contact_groups(roads)
    with patch.object(scoring, "_contacts", None):
        assert actual == scoring._contact_groups(roads)
    return actual


def test_genuine_gap_stays_disconnected():
    pytest.importorskip("opt3mf._contacts")
    roads = [
        (0, 0, 1, 0, 0.0, 0.2, 0.4, 1.0),
        (0, 0, 1, 0, 0.25, 0.45, 0.4, 1.0),
    ]
    labels = _labels(roads)
    assert labels[0] != labels[1]
