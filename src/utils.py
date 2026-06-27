"""共通定数・ユーティリティ。

設定値はここに集約し、後から方式やしきい値を追加しやすくする（仕様 10.2 / 10.3）。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------

# 対応画像形式（仕様 6.2）
SUPPORTED_EXTENSIONS: tuple[str, ...] = ("png", "jpg", "jpeg", "bmp")

# 入力画像として受け付ける最小サイズ（仕様 7.1 エラー条件）
MIN_IMAGE_SIZE: int = 16

# 位置合わせ方式（仕様 6.3 / 7.3）
METHOD_ORB = "ORB特徴点検出"
METHOD_AKAZE = "AKAZE特徴点検出"
METHOD_TEMPLATE = "テンプレートマッチング"
METHOD_PHASE = "位相相関"
ALIGN_METHODS: tuple[str, ...] = (METHOD_ORB, METHOD_AKAZE, METHOD_TEMPLATE, METHOD_PHASE)

# 位置合わせ成功条件（仕様 9.2）
MIN_MATCH_COUNT: int = 10          # 良好マッチ数の下限
MAX_OFFSET_RATIO: float = 0.5      # 画像サイズに対する許容ずれ量の上限

# テンプレートマッチングの拡大率探索範囲（仕様 7.3 拡大縮小対応）
TEMPLATE_SCALE_MIN: float = 0.5
TEMPLATE_SCALE_MAX: float = 2.0
TEMPLATE_SCALE_STEPS: int = 31

# 差分しきい値の既定値（仕様 6.3）
DEFAULT_DIFF_THRESHOLD: int = 30

# 判定しきい値（仕様 9.1）
JUDGE_OK_MAX: float = 1.0          # 差分率 [%] < 1.0 -> OK
JUDGE_WARNING_MAX: float = 5.0     # 1.0 <= 差分率 < 5.0 -> Warning, それ以上 NG


@dataclass
class AlignResult:
    """位置合わせ結果（仕様 7.3 出力）。"""

    aligned: np.ndarray            # 位置合わせ後の比較画像
    offset_x: float                # 推定ずれ量 X（基準に合わせる補正量。+dx ずれ→ -dx）
    offset_y: float                # 推定ずれ量 Y（同上）
    match_count: int               # マッチング数
    success: bool                  # 位置合わせ成功 / 失敗
    method: str                    # 使用した方式
    message: str = ""              # 補足（失敗理由など）
    scale: float = 1.0             # 推定拡大縮小率（1.0=等倍、>1で拡大）
    valid_mask: np.ndarray | None = None  # 有効領域（重なり）マスク。Noneなら全面


@dataclass
class DiffResult:
    """差分結果（仕様 7.6 出力）。"""

    diff_image: np.ndarray         # 差分（強調）画像
    diff_pixels: int               # 差分ピクセル数
    diff_ratio: float              # 差分率 [%]（評価領域内の割合）
    has_diff: bool                 # 差分あり / なし
    valid_ratio: float = 100.0     # 画像全体に対する評価領域（重なり）の割合 [%]


def to_gray(image: np.ndarray) -> np.ndarray:
    """BGR / グレースケールのどちらでもグレースケールを返す。"""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def ensure_same_size(base: np.ndarray, target: np.ndarray) -> np.ndarray:
    """target を base と同じ高さ・幅にリサイズして返す（必要時のみ）。"""
    if base.shape[:2] == target.shape[:2]:
        return target
    h, w = base.shape[:2]
    return cv2.resize(target, (w, h), interpolation=cv2.INTER_LINEAR)


def judge(diff_ratio: float) -> str:
    """差分率 [%] から OK / Warning / NG を判定（仕様 9.1）。"""
    if diff_ratio < JUDGE_OK_MAX:
        return "OK"
    if diff_ratio < JUDGE_WARNING_MAX:
        return "Warning"
    return "NG"
