"""位置合わせ機能のテスト（仕様 7.3 / 7.4 / 9.2）。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.aligner import align, manual_shift
from src.utils import METHOD_AKAZE, METHOD_ORB, METHOD_PHASE, METHOD_TEMPLATE


def _make_textured_image(w=320, h=240):
    """特徴点が出るようランダムな矩形を散らした画像を作る。"""
    rng = np.random.default_rng(0)
    img = np.full((h, w, 3), 255, np.uint8)
    for _ in range(40):
        x, y = rng.integers(0, w - 30), rng.integers(0, h - 30)
        color = tuple(int(c) for c in rng.integers(0, 200, 3))
        cv2.rectangle(img, (x, y), (x + 25, y + 25), color, -1)
    return img


def _shift(img, dx, dy):
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]))


def _scale(img, s):
    """画像中心を基準に s 倍に拡大縮小する（キャンバスサイズは保つ）。"""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 0, s)
    return cv2.warpAffine(img, m, (w, h))


# offset_* は「比較画像を基準に合わせるための補正量（warp 平行移動）」を表す。
# 比較画像が base に対して +dx ずれている場合、補正量は -dx になる。
def test_phase_correlation_recovers_shift():
    base = _make_textured_image()
    target = _shift(base, 12, -8)
    res = align(base, target, METHOD_PHASE)
    assert res.success
    assert abs(res.offset_x - (-12)) < 2
    assert abs(res.offset_y - 8) < 2


def test_template_recovers_shift():
    base = _make_textured_image()
    target = _shift(base, 10, 6)
    res = align(base, target, METHOD_TEMPLATE)
    assert res.success
    assert abs(res.offset_x - (-10)) < 2
    assert abs(res.offset_y - (-6)) < 2


def test_orb_aligns_shifted_image():
    base = _make_textured_image()
    target = _shift(base, 9, 5)
    res = align(base, target, METHOD_ORB)
    assert res.success
    assert res.match_count > 0


def test_akaze_runs():
    base = _make_textured_image()
    target = _shift(base, 4, 4)
    res = align(base, target, METHOD_AKAZE)
    # AKAZE は環境差があるため成功可否は問わず、例外なく結果が返ることを確認
    assert res.method == METHOD_AKAZE


def test_blank_image_fails_features():
    blank = np.full((240, 320, 3), 255, np.uint8)
    res = align(blank, blank, METHOD_ORB)
    assert not res.success  # 特徴点不足で失敗（仕様 9.2）


def test_manual_shift_applies_offset():
    base = _make_textured_image()
    target = _shift(base, 20, 0)
    res = manual_shift(base, target, -20, 0)
    assert res.success
    # 手動補正で打ち消すと基準に近づく
    err_before = cv2.absdiff(base, target).mean()
    err_after = cv2.absdiff(base, res.aligned).mean()
    assert err_after < err_before


# --- 拡大縮小対応（仕様 7.3 / 7.4） ---------------------------------------
def test_pure_shift_keeps_scale_near_one():
    base = _make_textured_image()
    target = _shift(base, 10, 6)
    res = align(base, target, METHOD_TEMPLATE)
    assert abs(res.scale - 1.0) < 0.1  # 平行移動だけなら拡大率は約1.0


def test_template_recovers_scale():
    base = _make_textured_image()
    target = _scale(base, 1.2)            # 比較画像が 1.2 倍に拡大されている
    res = align(base, target, METHOD_TEMPLATE)
    assert res.success
    assert abs(res.scale - 1 / 1.2) < 0.1  # 基準に戻すには約 0.83 倍


def test_orb_recovers_scale():
    base = _make_textured_image()
    target = _scale(base, 1.25)
    res = align(base, target, METHOD_ORB)
    assert res.success
    assert abs(res.scale - 1 / 1.25) < 0.08


def test_align_handles_different_sizes():
    base = _make_textured_image(320, 240)
    target = cv2.resize(base, (400, 300))   # サイズの異なる比較画像
    res = align(base, target, METHOD_ORB)
    assert res.success
    assert res.aligned.shape[:2] == base.shape[:2]


def _center(img):
    """周辺（縮小で生じる黒縁）の影響を避けるため中央部だけ取り出す。"""
    h, w = img.shape[:2]
    return img[h // 4:h * 3 // 4, w // 4:w * 3 // 4]


def test_manual_scale_reduces_error_and_reports():
    base = _make_textured_image()
    target = _scale(base, 1.3)              # 拡大された比較画像
    res = manual_shift(base, target, 0, 0, scale=1 / 1.3)
    assert res.success
    assert abs(res.scale - 1 / 1.3) < 1e-6
    # 縮小して戻すと中央部は基準にほぼ一致する（周辺は元から失われているため中央で比較）
    err_before = cv2.absdiff(_center(base), _center(target)).mean()
    err_after = cv2.absdiff(_center(base), _center(res.aligned)).mean()
    assert err_after < err_before
