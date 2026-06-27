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


def test_valid_mask_excludes_nonoverlap_region():
    """非重複領域はマスクで除外され、差分率・評価領域に反映される（仕様 9.1）。"""
    base = np.zeros((100, 100, 3), np.uint8)
    aligned = base.copy()
    aligned[:50, :, :] = 255          # 上半分だけが大きく異なる
    mask = np.zeros((100, 100), np.uint8)
    mask[50:, :] = 255                # 下半分（一致している側）だけを評価対象にする

    res = compute_diff(base, aligned, threshold=30, valid_mask=mask)
    assert res.diff_pixels == 0       # 差分は評価対象外（上半分）にしかない
    assert res.diff_ratio == 0.0
    assert abs(res.valid_ratio - 50.0) < 0.1

    # マスクなしだと上半分が差分として数えられる
    full = compute_diff(base, aligned, threshold=30)
    assert abs(full.diff_ratio - 50.0) < 0.1
    assert full.valid_ratio == 100.0


def test_valid_mask_ratio_is_over_overlap_only():
    """差分率の分母が重なり領域になっている（部分一致でも過大評価しない）。"""
    base = np.zeros((100, 100, 3), np.uint8)
    aligned = base.copy()
    aligned[60:70, 60:70, :] = 255    # 評価対象内の 100px が差分
    mask = np.zeros((100, 100), np.uint8)
    mask[50:, 50:] = 255              # 重なりは 50x50 = 2500px

    res = compute_diff(base, aligned, threshold=30, valid_mask=mask)
    assert res.diff_pixels == 100
    assert abs(res.diff_ratio - (100 / 2500 * 100)) < 1e-6  # 4.0%
    assert abs(res.valid_ratio - 25.0) < 0.1


def test_judge_thresholds():
    assert judge(0.5) == "OK"
    assert judge(1.0) == "Warning"
    assert judge(4.99) == "Warning"
    assert judge(5.0) == "NG"
