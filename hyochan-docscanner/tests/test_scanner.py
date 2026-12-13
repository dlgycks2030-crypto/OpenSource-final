import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "samples"))

from docscan import MODES, enhance, find_document_corners, four_point_transform, order_points, scan  # noqa: E402
from make_sample import make_photo  # noqa: E402


def test_order_points():
    pts = np.float32([[10, 100], [100, 0], [0, 0], [100, 100]])
    np.testing.assert_array_equal(order_points(pts), [[0, 0], [100, 0], [100, 100], [10, 100]])


def test_detect_corners_on_sample():
    photo, truth = make_photo()
    corners = find_document_corners(photo)
    assert corners is not None
    # 각 꼭짓점이 정답에서 15px 이내
    assert np.abs(corners - truth).max() < 15


def test_warp_output_is_upright():
    photo, truth = make_photo()
    out = four_point_transform(photo, truth)
    h, w = out.shape[:2]
    assert h > w  # 세로로 긴 문서
    assert h / w < 1.5


@pytest.mark.parametrize("mode", MODES)
def test_enhance_modes(mode):
    img = np.full((50, 40, 3), 200, np.uint8)
    out = enhance(img, mode)
    assert out.shape[:2] == (50, 40)


def test_bw_is_binary():
    photo, truth = make_photo()
    out = enhance(four_point_transform(photo, truth), "bw")
    assert set(np.unique(out)) <= {0, 255}


def test_invalid_mode():
    with pytest.raises(ValueError):
        enhance(np.zeros((10, 10, 3), np.uint8), "sepia")


def test_scan_without_document():
    blank = np.full((300, 300, 3), 128, np.uint8)
    result = scan(blank)
    assert not result.found
    assert result.scanned.shape[:2] == (300, 300)
