from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from ng.forensics import (
    ela,
    srm_channels,
    seven_channel,
    forensic_stats,
    jpeg_stack,
)
from ng.forge import make_edit


def test_ela_shapes_and_ranges():
    h, w = 120, 160
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

    ela_map = ela(img, quality=90)
    assert ela_map.shape == (h, w)
    assert ela_map.dtype == np.float32
    assert 0.0 <= np.min(ela_map)
    assert np.max(ela_map) <= 1.0


def test_srm_channels_shapes_and_ranges():
    h, w = 120, 160
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

    srm = srm_channels(img)
    assert srm.shape == (3, h, w)
    assert srm.dtype == np.float32
    assert 0.0 <= np.min(srm)
    assert np.max(srm) <= 1.0


def test_seven_channel_shape_and_norm():
    h, w = 200, 200
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

    out = seven_channel(img, size=384)
    assert out.shape == (7, 384, 384)
    assert out.dtype == np.float32
    # Verify channels: RGB is ImageNet normalized, ELA and SRM are in [0, 1]
    # ELA is channel 3
    assert 0.0 <= np.min(out[3]) <= 1.0
    # SRM are channels 4, 5, 6
    for c in range(4, 7):
        assert 0.0 <= np.min(out[c]) <= 1.0


def test_forensic_stats_shape_and_ranges():
    h, w = 128, 128
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

    stats = forensic_stats(img)
    assert stats.shape == (6,)
    assert stats.dtype == np.float32
    # Stats: ela mean, max, 95th; 3 srm energies
    assert np.all(stats >= 0.0)
    assert stats[0] <= stats[2] <= stats[1]  # mean <= 95th <= max


def test_jpeg_stack_shape_and_ranges():
    h, w = 64, 64
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

    stack = jpeg_stack(img, qualities=range(50, 100, 5))
    assert stack.shape == (10, h, w)
    assert stack.dtype == np.float32
    assert 0.0 <= np.min(stack)
    assert np.max(stack) <= 1.0


def test_determinism():
    h, w = 80, 80
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

    ela1 = ela(img, quality=90)
    ela2 = ela(img, quality=90)
    np.testing.assert_array_equal(ela1, ela2)

    srm1 = srm_channels(img)
    srm2 = srm_channels(img)
    np.testing.assert_array_equal(srm1, srm2)

    stats1 = forensic_stats(img)
    stats2 = forensic_stats(img)
    np.testing.assert_array_equal(stats1, stats2)


def test_ela_higher_in_splice():
    # Test on 20 synthetic splices: ELA higher inside pasted region than outside
    # Expect ratio > 1.0 on at least 70% (14/20) of cases
    ratios_greater_than_one = 0
    num_trials = 20

    for seed in range(num_trials):
        rng = np.random.default_rng(1000 + seed)
        # Background image compressed at Q75
        base_bg = rng.integers(50, 200, (128, 128, 3), dtype=np.uint8)
        # Donor image with different texture
        donor = rng.integers(20, 240, (128, 128, 3), dtype=np.uint8)

        # Create splice without second re-save first to create discrepancy, or test after edit
        edited, mask, _ = make_edit(base_bg, donor, kind="splice", rng=rng)

        # Compute ELA map
        ela_map = ela(edited, quality=90)

        # Region inside mask vs outside mask
        inside_mask = mask > 0
        outside_mask = ~inside_mask

        if np.count_nonzero(inside_mask) > 10 and np.count_nonzero(outside_mask) > 10:
            mean_inside = float(np.mean(ela_map[inside_mask]))
            mean_outside = float(np.mean(ela_map[outside_mask]))
            if mean_outside > 1e-6:
                ratio = mean_inside / mean_outside
                if ratio > 1.0:
                    ratios_greater_than_one += 1

    # At least 70% (14 out of 20)
    success_rate = ratios_greater_than_one / num_trials
    assert success_rate >= 0.70, f"ELA splice detection rate {success_rate:.2f} was below 0.70"
