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
) -> DiffResult:
    """基準画像と位置合わせ後画像の差分を計算する（仕様 7.6）。

    Args:
        threshold: 差分として検出する輝度差のしきい値（仕様 6.3）。
        emphasize: 差分箇所を赤で強調表示するか（仕様 6.3 差分強調表示）。
    """
    aligned = ensure_same_size(base, aligned)

    base_gray = to_gray(base)
    aligned_gray = to_gray(aligned)

    abs_diff = cv2.absdiff(base_gray, aligned_gray)
    _, mask = cv2.threshold(abs_diff, threshold, 255, cv2.THRESH_BINARY)

    diff_pixels = int(np.count_nonzero(mask))
    total = mask.shape[0] * mask.shape[1]
    diff_ratio = (diff_pixels / total) * 100 if total else 0.0

    if emphasize:
        # 基準画像を暗めに敷き、差分箇所を赤でハイライト
        canvas = base if base.ndim == 3 else cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
        diff_image = (canvas * 0.5).astype(np.uint8)
        diff_image[mask > 0] = (0, 0, 255)  # BGR: 赤
    else:
        diff_image = cv2.cvtColor(abs_diff, cv2.COLOR_GRAY2BGR)

    return DiffResult(
        diff_image=diff_image,
        diff_pixels=diff_pixels,
        diff_ratio=diff_ratio,
        has_diff=diff_pixels > 0,
    )
