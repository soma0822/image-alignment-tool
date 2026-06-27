"""自動位置合わせ・手動補正（仕様 7.3 / 7.4）。

各方式は `align(base, target, method)` から呼び分ける。新方式の追加は
`_METHOD_DISPATCH` への登録のみで済むようにしている（仕様 10.2 / 10.3）。
"""
from __future__ import annotations

import cv2
import numpy as np

from .utils import (
    ALIGN_METHODS,
    MAX_OFFSET_RATIO,
    METHOD_AKAZE,
    METHOD_ORB,
    METHOD_PHASE,
    METHOD_TEMPLATE,
    MIN_MATCH_COUNT,
    AlignResult,
    ensure_same_size,
    to_gray,
)


def _offset_too_large(dx: float, dy: float, shape: tuple[int, int]) -> bool:
    """推定ずれ量が極端に大きいか（仕様 9.2）。"""
    h, w = shape[:2]
    return abs(dx) > w * MAX_OFFSET_RATIO or abs(dy) > h * MAX_OFFSET_RATIO


def _warp_affine(target: np.ndarray, matrix: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape[:2]
    return cv2.warpAffine(target, matrix, (w, h))


def _align_features(
    base: np.ndarray, target: np.ndarray, method: str
) -> AlignResult:
    """ORB / AKAZE による特徴点ベースの位置合わせ（仕様 7.3）。"""
    base_gray = to_gray(base)
    target_gray = to_gray(target)

    if method == METHOD_ORB:
        detector = cv2.ORB_create(nfeatures=2000)
        norm = cv2.NORM_HAMMING
    else:  # AKAZE
        detector = cv2.AKAZE_create()
        norm = cv2.NORM_HAMMING

    kp1, des1 = detector.detectAndCompute(base_gray, None)
    kp2, des2 = detector.detectAndCompute(target_gray, None)

    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return AlignResult(target, 0.0, 0.0, 0, False, method, "特徴点が十分に検出できませんでした")

    matcher = cv2.BFMatcher(norm)
    raw = matcher.knnMatch(des2, des1, k=2)
    good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]

    if len(good) < MIN_MATCH_COUNT:
        return AlignResult(
            target, 0.0, 0.0, len(good), False, method,
            f"マッチング数が不足しています（{len(good)} < {MIN_MATCH_COUNT}）",
        )

    src = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC)
    if matrix is None:
        return AlignResult(target, 0.0, 0.0, len(good), False, method, "変換行列の算出に失敗しました")

    dx, dy = float(matrix[0, 2]), float(matrix[1, 2])
    if _offset_too_large(dx, dy, base.shape):
        return AlignResult(target, dx, dy, len(good), False, method, "推定ずれ量が極端に大きいため失敗としました")

    aligned = _warp_affine(target, matrix, base.shape)
    n_inliers = int(inliers.sum()) if inliers is not None else len(good)
    return AlignResult(aligned, dx, dy, n_inliers, True, method)


def _align_template(base: np.ndarray, target: np.ndarray, method: str) -> AlignResult:
    """テンプレートマッチングによる平行移動推定（仕様 7.3）。

    比較画像の中央部をテンプレートとして基準画像内で探索し、平行移動量を求める。
    """
    base_gray = to_gray(base)
    target_gray = to_gray(target)
    h, w = target_gray.shape[:2]

    # 中央 50% をテンプレートに使う
    ty0, ty1 = h // 4, h * 3 // 4
    tx0, tx1 = w // 4, w * 3 // 4
    template = target_gray[ty0:ty1, tx0:tx1]
    if template.shape[0] < 1 or template.shape[1] < 1 or base_gray.shape[0] < template.shape[0] or base_gray.shape[1] < template.shape[1]:
        return AlignResult(target, 0.0, 0.0, 0, False, method, "テンプレート探索に失敗しました")

    res = cv2.matchTemplate(base_gray, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)

    dx = float(max_loc[0] - tx0)
    dy = float(max_loc[1] - ty0)
    if _offset_too_large(dx, dy, base.shape):
        return AlignResult(target, dx, dy, 0, False, method, "推定ずれ量が極端に大きいため失敗としました")

    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    aligned = _warp_affine(target, matrix, base.shape)
    # 相関スコアを 0-100 のマッチ指標として流用
    return AlignResult(aligned, dx, dy, int(max(max_val, 0) * 100), True, method)


def _align_phase(base: np.ndarray, target: np.ndarray, method: str) -> AlignResult:
    """位相相関による平行移動推定（仕様 7.3）。"""
    base_gray = np.float32(to_gray(base))
    target_gray = np.float32(to_gray(target))
    (dx, dy), response = cv2.phaseCorrelate(target_gray, base_gray)

    if _offset_too_large(dx, dy, base.shape):
        return AlignResult(target, dx, dy, 0, False, method, "推定ずれ量が極端に大きいため失敗としました")

    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    aligned = _warp_affine(target, matrix, base.shape)
    return AlignResult(aligned, dx, dy, int(max(response, 0) * 100), True, method)


_METHOD_DISPATCH = {
    METHOD_ORB: _align_features,
    METHOD_AKAZE: _align_features,
    METHOD_TEMPLATE: _align_template,
    METHOD_PHASE: _align_phase,
}


def align(base: np.ndarray, target: np.ndarray, method: str = METHOD_ORB) -> AlignResult:
    """指定方式で比較画像を基準画像に合わせて補正する（仕様 7.3）。"""
    if method not in _METHOD_DISPATCH:
        raise ValueError(f"未知の位置合わせ方式です: {method}（対応: {ALIGN_METHODS}）")

    if base.shape[:2] != target.shape[:2]:
        # サイズ不一致は補正前に基準サイズへ揃える（仕様 9.2 を満たすための前処理）
        target = ensure_same_size(base, target)

    return _METHOD_DISPATCH[method](base, target, method)


def manual_shift(base: np.ndarray, target: np.ndarray, offset_x: float, offset_y: float) -> AlignResult:
    """手動でずれ量を指定して補正する（仕様 7.4）。"""
    target = ensure_same_size(base, target)
    matrix = np.float32([[1, 0, offset_x], [0, 1, offset_y]])
    aligned = _warp_affine(target, matrix, base.shape)
    return AlignResult(aligned, float(offset_x), float(offset_y), 0, True, "手動補正")
