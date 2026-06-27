"""画像位置合わせ・差分検出支援ツール（Streamlit UI）。

仕様 8（画面仕様）に沿ったメイン画面 / 結果表示画面を実装。
"""
from __future__ import annotations

from datetime import datetime

import cv2
import streamlit as st

from src.aligner import align, manual_shift
from src.diff_detector import compute_diff, make_overlay
from src.image_loader import ImageLoadError, load_image, preprocess
from src.report_generator import (
    build_report_row,
    to_csv_bytes,
    to_excel_bytes,
    to_png_bytes,
)
from src.utils import (
    ALIGN_METHODS,
    DEFAULT_DIFF_THRESHOLD,
    SUPPORTED_EXTENSIONS,
    judge,
)

st.set_page_config(page_title="画像位置合わせ・差分検出ツール", layout="wide")


def _show(image, caption: str) -> None:
    """BGR(OpenCV) を RGB に変換して表示。"""
    if image.ndim == 2:
        st.image(image, caption=caption, use_container_width=True, clamp=True)
    else:
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=caption, use_container_width=True)


# ---------------------------------------------------------------------------
# メイン画面（仕様 8.1）
# ---------------------------------------------------------------------------
st.title("🖼️ 画像位置合わせ・差分検出支援ツール")
st.caption(
    "2枚の画像の位置ずれを自動補正し、重ね合わせ・差分を可視化する評価支援ツールです。"
)

with st.sidebar:
    st.header("設定")
    method = st.selectbox("位置合わせ方式", ALIGN_METHODS, index=0)
    threshold = st.slider("差分しきい値（輝度差）", 0, 255, DEFAULT_DIFF_THRESHOLD)
    use_gray = st.checkbox("グレースケール変換", value=False)
    emphasize = st.checkbox("差分強調表示", value=True)
    denoise = st.checkbox("ノイズ低減（前処理）", value=False)
    edge = st.checkbox("エッジ強調（前処理）", value=False)
    enable_report = st.checkbox("レポート出力", value=True)

    st.divider()
    st.subheader("手動補正（任意）")
    use_manual = st.checkbox("自動の代わりに手動補正を使う", value=False)
    offset_x = st.number_input("X方向オフセット", value=0, step=1, disabled=not use_manual)
    offset_y = st.number_input("Y方向オフセット", value=0, step=1, disabled=not use_manual)

col_a, col_b = st.columns(2)
with col_a:
    base_file = st.file_uploader("基準画像", type=list(SUPPORTED_EXTENSIONS), key="base")
with col_b:
    target_file = st.file_uploader("比較画像", type=list(SUPPORTED_EXTENSIONS), key="target")

run = st.button("▶ 実行", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# 結果表示画面（仕様 8.2）
# ---------------------------------------------------------------------------
if run:
    if base_file is None or target_file is None:
        st.error("基準画像と比較画像の両方をアップロードしてください。")  # 仕様 7.1
        st.stop()

    try:
        base = load_image(base_file.getvalue(), base_file.name)
        target = load_image(target_file.getvalue(), target_file.name)
    except ImageLoadError as e:
        st.error(str(e))
        st.stop()

    # 前処理（仕様 7.2）— 位置合わせ・差分の入力に反映
    base_p = preprocess(base, grayscale=use_gray, denoise=denoise, edge_enhance=edge)
    target_p = preprocess(target, grayscale=use_gray, denoise=denoise, edge_enhance=edge)

    # 位置合わせ（仕様 7.3 / 7.4）
    if use_manual:
        result = manual_shift(base_p, target_p, offset_x, offset_y)
    else:
        result = align(base_p, target_p, method)
        if not result.success:
            st.warning(
                f"自動位置合わせに失敗しました: {result.message}\n"
                "サイドバーの「手動補正」をお試しください。"
            )

    # 差分・重ね合わせ（仕様 7.5 / 7.6）
    overlay = make_overlay(base_p, result.aligned)
    diff = compute_diff(base_p, result.aligned, threshold, emphasize=emphasize)
    verdict = judge(diff.diff_ratio)

    # --- メトリクス
    st.subheader("判定結果")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("X方向ずれ量", f"{result.offset_x:.1f}")
    m2.metric("Y方向ずれ量", f"{result.offset_y:.1f}")
    m3.metric("差分率", f"{diff.diff_ratio:.2f}%")
    verdict_icon = {"OK": "✅ OK", "Warning": "⚠️ Warning", "NG": "❌ NG"}[verdict]
    m4.metric("判定", verdict_icon)
    st.caption(
        f"方式: {result.method} ／ マッチング数: {result.match_count} ／ "
        f"差分ピクセル数: {diff.diff_pixels} ／ 位置合わせ: "
        f"{'成功' if result.success else '失敗'}"
    )

    # --- 画像群
    st.subheader("画像")
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        _show(base, "基準画像")
    with r1c2:
        _show(target, "比較画像")
    with r1c3:
        _show(result.aligned, "位置合わせ後画像")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        _show(overlay, "重ね合わせ画像")
    with r2c2:
        _show(diff.diff_image, "差分画像")

    # --- レポート出力（仕様 7.7）
    if enable_report:
        st.subheader("レポート出力")
        row = build_report_row(
            base_file.name, target_file.name, result, diff, datetime.now()
        )
        st.dataframe([row], use_container_width=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button("CSV", to_csv_bytes(row), f"report_{ts}.csv", "text/csv")
        d2.download_button(
            "Excel",
            to_excel_bytes(row),
            f"report_{ts}.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        d3.download_button("差分画像PNG", to_png_bytes(diff.diff_image), f"diff_{ts}.png", "image/png")
        d4.download_button("位置合わせ後PNG", to_png_bytes(result.aligned), f"aligned_{ts}.png", "image/png")
else:
    st.info("画像を2枚アップロードして「実行」を押してください。")
