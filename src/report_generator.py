"""レポート出力（CSV / Excel / PNG）（仕様 7.7）。"""
from __future__ import annotations

import io
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from .utils import AlignResult, DiffResult, judge


def build_report_row(
    base_name: str,
    target_name: str,
    align_result: AlignResult,
    diff_result: DiffResult,
    timestamp: datetime | None = None,
    nudge_x: int = 0,
    nudge_y: int = 0,
    nudge_scale: float = 1.0,
) -> dict[str, object]:
    """レポート1行分の項目を組み立てる（仕様 7.7 レポート内容）。

    `align_result.offset_x/offset_y/scale` は微調整を含めた最終的な値を渡す前提。
    `nudge_x/nudge_y/nudge_scale` には矢印キー等による微調整量を渡し、内訳を記録する。
    """
    ts = timestamp or datetime.now()
    return {
        "処理日時": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "基準画像名": base_name,
        "比較画像名": target_name,
        "位置合わせ方式": align_result.method,
        "X方向ずれ量": round(align_result.offset_x, 2),
        "Y方向ずれ量": round(align_result.offset_y, 2),
        "拡大縮小率": round(align_result.scale, 4),
        "手動微調整X": nudge_x,
        "手動微調整Y": nudge_y,
        "手動拡大縮小率": round(nudge_scale, 4),
        "マッチング数": align_result.match_count,
        "差分ピクセル数": diff_result.diff_pixels,
        "差分率[%]": round(diff_result.diff_ratio, 3),
        "判定結果": judge(diff_result.diff_ratio),
    }


def to_dataframe(row: dict[str, object]) -> pd.DataFrame:
    return pd.DataFrame([row])


def to_csv_bytes(row: dict[str, object]) -> bytes:
    """CSV バイト列（Excel で文字化けしないよう BOM 付き UTF-8）。"""
    return to_dataframe(row).to_csv(index=False).encode("utf-8-sig")


def to_excel_bytes(row: dict[str, object]) -> bytes:
    """Excel(.xlsx) バイト列。"""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        to_dataframe(row).to_excel(writer, index=False, sheet_name="result")
    return buffer.getvalue()


def to_png_bytes(image: np.ndarray) -> bytes:
    """ndarray(BGR/グレースケール) を PNG バイト列に変換。"""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG エンコードに失敗しました")
    return encoded.tobytes()
