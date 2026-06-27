"""差分画像生成・重ね合わせ画像生成（仕様 7.5 / 7.6）。"""
from __future__ import annotations

import cv2
import numpy as np

from .utils import DiffResult, ensure_same_size, to_gray


def make_overlay(base: np.ndarray, aligned: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """基準画像と位置合わせ後画像の半透明オーバーレイ（仕様 7.5）。"""
    aligned = ensure_same_size(base, aligned)
    base_bgr = base if base.ndim == 3 else cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    aligned_bgr = aligned if aligned.ndim == 3 else cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(base_bgr, alpha, aligned_bgr, 1 - alpha, 0)


def compute_diff(
    base: np.ndarray,
    aligned: np.ndarray,
    threshold: int,
    emphasize: bool = True,
    valid_mask: np.ndarray | None = None,
) -> DiffResult:
    """基準画像と位置合わせ後画像の差分を計算する（仕様 7.6）。

    Args:
        threshold: 差分として検出する輝度差のしきい値（仕様 6.3）。
        emphasize: 差分箇所を赤で強調表示するか（仕様 6.3 差分強調表示）。
        valid_mask: 評価対象とする有効領域（重なり）マスク。一部切り出しや縮小で
            生じた非重複領域を差分率から除外するために使う（仕様 9.1 部分一致対応）。
            None の場合は画像全体を評価する。
    """
    aligned = ensure_same_size(base, aligned)

    base_gray = to_gray(base)
    aligned_gray = to_gray(aligned)

    abs_diff = cv2.absdiff(base_gray, aligned_gray)
    _, mask = cv2.threshold(abs_diff, threshold, 255, cv2.THRESH_BINARY)

    h, w = mask.shape[:2]
    if valid_mask is not None:
        valid = ensure_same_size(base, valid_mask) > 0
        mask[~valid] = 0  # 非重複領域は差分から除外
        total = int(np.count_nonzero(valid))
    else:
        valid = None
        total = h * w

    diff_pixels = int(np.count_nonzero(mask))
    diff_ratio = (diff_pixels / total) * 100 if total else 0.0
    valid_ratio = (total / (h * w)) * 100 if h * w else 0.0

    if emphasize:
        # 基準画像を暗めに敷き、差分箇所を赤でハイライト
        canvas = base if base.ndim == 3 else cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
        diff_image = (canvas * 0.5).astype(np.uint8)
        diff_image[mask > 0] = (0, 0, 255)  # BGR: 赤
    else:
        diff_image = cv2.cvtColor(abs_diff, cv2.COLOR_GRAY2BGR)

    if valid is not None:
        # 評価対象外（非重複）の領域はグレーで塗り、評価していないことを示す
        diff_image[~valid] = (60, 60, 60)

    return DiffResult(
        diff_image=diff_image,
        diff_pixels=diff_pixels,
        diff_ratio=diff_ratio,
        has_diff=diff_pixels > 0,
        valid_ratio=valid_ratio,
    )
