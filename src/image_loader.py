"""画像アップロード・読み込み・前処理（仕様 7.1 / 7.2）。"""
from __future__ import annotations

import os

import cv2
import numpy as np

from .utils import MIN_IMAGE_SIZE, SUPPORTED_EXTENSIONS


class ImageLoadError(ValueError):
    """画像読み込みに関するエラー（仕様 7.1 エラー条件）。"""


def is_supported_extension(filename: str) -> bool:
    """対応拡張子かどうか（仕様 6.2）。"""
    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    return ext in SUPPORTED_EXTENSIONS


def load_image(data: bytes, filename: str = "") -> np.ndarray:
    """バイト列を BGR の ndarray として読み込む。

    Streamlit の UploadedFile.read() の戻り値をそのまま渡せる。

    Raises:
        ImageLoadError: 非対応形式・デコード失敗・サイズが極端に小さい場合。
    """
    if filename and not is_supported_extension(filename):
        raise ImageLoadError(
            f"非対応の画像形式です: {filename}（対応: {', '.join(SUPPORTED_EXTENSIONS)}）"
        )

    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ImageLoadError(f"画像をデコードできませんでした: {filename or '(無名)'}")

    h, w = image.shape[:2]
    if h < MIN_IMAGE_SIZE or w < MIN_IMAGE_SIZE:
        raise ImageLoadError(
            f"画像サイズが小さすぎます: {w}x{h}（最小 {MIN_IMAGE_SIZE}px）"
        )
    return image


def load_image_from_path(path: str) -> np.ndarray:
    """ファイルパスから読み込む（テスト・CLI 用）。"""
    with open(path, "rb") as f:
        return load_image(f.read(), filename=path)


def preprocess(
    image: np.ndarray,
    grayscale: bool = False,
    denoise: bool = False,
    edge_enhance: bool = False,
) -> np.ndarray:
    """位置合わせ・差分検出の精度安定のための前処理（仕様 7.2）。

    Args:
        grayscale: グレースケール変換 ON/OFF。
        denoise: ノイズ低減（ガウシアンぼかし）。
        edge_enhance: エッジ強調（アンシャープマスク）。
    """
    result = image
    if denoise:
        result = cv2.GaussianBlur(result, (3, 3), 0)
    if edge_enhance:
        blur = cv2.GaussianBlur(result, (0, 0), 3)
        result = cv2.addWeighted(result, 1.5, blur, -0.5, 0)
    if grayscale and result.ndim == 3:
        result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    return result
