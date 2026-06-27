"""差分検出機能のテスト（仕様 7.6 / 9.1）。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.diff_detector import compute_diff, make_overlay
from src.utils import judge


def test_identical_images_have_no_diff():
    img = np.full((100, 100, 3), 128, np.uint8)
    res = compute_diff(img, img, threshold=30)
    assert res.diff_pixels == 0
    assert res.diff_ratio == 0.0
    assert not res.has_diff


def test_diff_ratio_counts_changed_pixels():
    base = np.zeros((100, 100, 3), np.uint8)
    target = base.copy()
    target[:10, :, :] = 255  # 10% の行を白に
    res = compute_diff(base, target, threshold=30)
    assert res.has_diff
    assert abs(res.diff_ratio - 10.0) < 0.1


def test_threshold_suppresses_small_diff():
    base = np.full((50, 50, 3), 100, np.uint8)
    target = np.full((50, 50, 3), 110, np.uint8)  # 輝度差 10
    assert compute_diff(base, target, threshold=30).diff_pixels == 0
    assert compute_diff(base, target, threshold=5).diff_pixels > 0


def test_overlay_keeps_size():
    base = np.full((80, 120, 3), 50, np.uint8)
    other = np.full((80, 120, 3), 200, np.uint8)
    out = make_overlay(base, other)
    assert out.shape == base.shape


def test_size_mismatch_is_resized():
    base = np.zeros((100, 100, 3), np.uint8)
    target = np.zeros((50, 50, 3), np.uint8)
    res = compute_diff(base, target, threshold=30)  # 例外なく処理できる（仕様 7.6 手順1）
    assert res.diff_image.shape[:2] == (100, 100)


def test_judge_thresholds():
    assert judge(0.5) == "OK"
    assert judge(1.0) == "Warning"
    assert judge(4.99) == "Warning"
    assert judge(5.0) == "NG"
