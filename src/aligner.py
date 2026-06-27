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
    TEMPLATE_SCALE_MAX,
    TEMPLATE_SCALE_MIN,
    TEMPLATE_SCALE_STEPS,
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


def _warp_with_mask(
    target: np.ndarray, matrix: np.ndarray, shape: tuple[int, int], mask_in: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """画像と「有効領域マスク」を同じ変換で warp する。

    マスクは「変換後に実画素が存在する範囲」を 255 で表す。一部切り出し画像や
    縮小で生じる余白を差分評価から除外する（仕様 9.1 部分一致対応）ために使う。
    mask_in を渡すと、その有効領域をさらに変換して伝播できる（微調整の連鎖用）。
    """
    h, w = shape[:2]
    aligned = cv2.warpAffine(target, matrix, (w, h))
    src_mask = mask_in if mask_in is not None else np.full(target.shape[:2], 255, np.uint8)
    warped = cv2.warpAffine(src_mask, matrix, (w, h), flags=cv2.INTER_NEAREST)
    return aligned, (warped > 0).astype(np.uint8) * 255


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

    # estimateAffinePartial2D は相似変換（拡大縮小+回転+平行移動）なので拡大率を取り出せる
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    aligned, mask = _warp_with_mask(target, matrix, base.shape)
    n_inliers = int(inliers.sum()) if inliers is not None else len(good)
    return AlignResult(aligned, dx, dy, n_inliers, True, method, scale=scale, valid_mask=mask)


def _align_template(base: np.ndarray, target: np.ndarray, method: str) -> AlignResult:
    """マルチスケール・テンプレートマッチングによる拡大縮小+平行移動推定（仕様 7.3）。

    比較画像の中央部をテンプレートとし、複数の倍率に拡大縮小しながら基準画像内で
    探索する。最も相関の高い倍率・位置から、拡大率と平行移動量を推定する。
    サイズの異なる画像や一部だけ切り取られた画像にも対応する。
    """
    base_gray = to_gray(base)
    target_gray = to_gray(target)
    h, w = target_gray.shape[:2]

    # 中央 50% をテンプレートに使う
    ty0, ty1 = h // 4, h * 3 // 4
    tx0, tx1 = w // 4, w * 3 // 4
    template = target_gray[ty0:ty1, tx0:tx1]
    if template.shape[0] < 1 or template.shape[1] < 1:
        return AlignResult(target, 0.0, 0.0, 0, False, method, "テンプレート探索に失敗しました")

    # テンプレート中央が指す元画像（target）上の点
    pt_x = (tx0 + tx1) / 2.0
    pt_y = (ty0 + ty1) / 2.0

    best = None  # (score, scale, dx, dy)
    for scale in np.linspace(TEMPLATE_SCALE_MIN, TEMPLATE_SCALE_MAX, TEMPLATE_SCALE_STEPS):
        tw = int(round(template.shape[1] * scale))
        th = int(round(template.shape[0] * scale))
        if tw < 8 or th < 8 or th > base_gray.shape[0] or tw > base_gray.shape[1]:
            continue
        scaled = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(base_gray, scaled, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        # マッチ領域の中心が基準画像上で指す座標
        center_x = max_loc[0] + tw / 2.0
        center_y = max_loc[1] + th / 2.0
        dx = center_x - scale * pt_x
        dy = center_y - scale * pt_y
        if best is None or max_val > best[0]:
            best = (max_val, float(scale), float(dx), float(dy))

    if best is None:
        return AlignResult(target, 0.0, 0.0, 0, False, method, "テンプレート探索に失敗しました")

    max_val, scale, dx, dy = best
    if _offset_too_large(dx, dy, base.shape):
        return AlignResult(target, dx, dy, 0, False, method, "推定ずれ量が極端に大きいため失敗としました", scale=scale)

    matrix = np.float32([[scale, 0, dx], [0, scale, dy]])
    aligned, mask = _warp_with_mask(target, matrix, base.shape)
    # 相関スコアを 0-100 のマッチ指標として流用
    return AlignResult(aligned, dx, dy, int(max(max_val, 0) * 100), True, method, scale=scale, valid_mask=mask)


def _align_phase(base: np.ndarray, target: np.ndarray, method: str) -> AlignResult:
    """位相相関による平行移動推定（仕様 7.3）。"""
    base_gray = np.float32(to_gray(base))
    target_gray = np.float32(to_gray(target))
    (dx, dy), response = cv2.phaseCorrelate(target_gray, base_gray)

    if _offset_too_large(dx, dy, base.shape):
        return AlignResult(target, dx, dy, 0, False, method, "推定ずれ量が極端に大きいため失敗としました")

    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    aligned, mask = _warp_with_mask(target, matrix, base.shape)
    return AlignResult(aligned, dx, dy, int(max(response, 0) * 100), True, method, valid_mask=mask)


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

    # 特徴点ベース・テンプレートは拡大縮小を変換行列で吸収できるため事前リサイズしない。
    # 位相相関は画素グリッドの一致が前提なので、サイズ違いは基準サイズへ揃える。
    if method == METHOD_PHASE and base.shape[:2] != target.shape[:2]:
        target = ensure_same_size(base, target)

    return _METHOD_DISPATCH[method](base, target, method)


def manual_shift(
    base: np.ndarray,
    target: np.ndarray,
    offset_x: float,
    offset_y: float,
    scale: float = 1.0,
    mask_in: np.ndarray | None = None,
) -> AlignResult:
    """手動でずれ量・拡大縮小率を指定して補正する（仕様 7.4）。

    scale は画像中心を基準に等倍拡大縮小し、その後 (offset_x, offset_y) だけ平行移動する。
    mask_in に元の有効領域を渡すと、同じ変換で伝播した有効領域マスクを返す
    （自動位置合わせ結果に微調整を重ねる連鎖で、重なり領域を保つため）。
    """
    target = ensure_same_size(base, target)
    h, w = base.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
    matrix[0, 2] += offset_x
    matrix[1, 2] += offset_y
    aligned, mask = _warp_with_mask(target, matrix, base.shape, mask_in=mask_in)
    return AlignResult(
        aligned, float(offset_x), float(offset_y), 0, True, "手動補正", scale=float(scale), valid_mask=mask
    )
