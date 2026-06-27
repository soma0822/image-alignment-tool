"""画像位置合わせ・差分検出支援ツール（Streamlit UI）。

仕様 8（画面仕様）に沿ったメイン画面 / 結果表示画面を実装。
実行後はキーボードの矢印キー（または画面の矢印ボタン）で位置合わせ後画像を
1px 単位で微調整し、差分を再計算できる。
"""
from __future__ import annotations

from datetime import datetime

import cv2
import streamlit as st
import streamlit.components.v1 as components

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
    AlignResult,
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
# セッション状態と微調整（手動ナッジ）
# ---------------------------------------------------------------------------
# 拡大縮小の刻み候補（表示ラベル → 倍率）。細かい調整ができるよう小さい刻みも用意。
ZOOM_STEPS = {"0.1%": 0.001, "0.5%": 0.005, "1%": 0.01, "2%": 0.02, "5%": 0.05}

st.session_state.setdefault("has_run", False)
st.session_state.setdefault("nudge_x", 0)
st.session_state.setdefault("nudge_y", 0)
st.session_state.setdefault("nudge_step", 1)
st.session_state.setdefault("nudge_scale", 1.0)
st.session_state.setdefault("zoom_step_label", "1%")


def _nudge(ddx: int, ddy: int) -> None:
    step = st.session_state.nudge_step
    st.session_state.nudge_x += ddx * step
    st.session_state.nudge_y += ddy * step


def _nudge_zoom(direction: int) -> None:
    """拡大(+1)/縮小(-1)方向に、選択中の刻みで微調整する。0.1〜10倍にクランプ。"""
    step = ZOOM_STEPS[st.session_state.zoom_step_label]
    st.session_state.nudge_scale = round(
        min(10.0, max(0.1, st.session_state.nudge_scale + direction * step)), 4
    )


def _reset_nudge() -> None:
    st.session_state.nudge_x = 0
    st.session_state.nudge_y = 0
    st.session_state.nudge_scale = 1.0


@st.cache_data(show_spinner=False)
def _compute_alignment(
    base_bytes, base_name, target_bytes, target_name,
    method, use_gray, denoise, edge, use_manual, m_off_x, m_off_y, m_scale,
):
    """重い読み込み・前処理・自動位置合わせをキャッシュする。

    微調整（矢印）による再描画では本関数は再計算されず、平行移動と差分だけを
    やり直すため操作が軽快になる。
    """
    base = load_image(base_bytes, base_name)
    target = load_image(target_bytes, target_name)
    base_p = preprocess(base, grayscale=use_gray, denoise=denoise, edge_enhance=edge)
    target_p = preprocess(target, grayscale=use_gray, denoise=denoise, edge_enhance=edge)
    if use_manual:
        result = manual_shift(base_p, target_p, m_off_x, m_off_y, scale=m_scale)
    else:
        result = align(base_p, target_p, method)
    return base, target, base_p, result


def _keyboard_bindings() -> None:
    """矢印キーを画面の微調整ボタンにバインドする（追加依存なし）。

    Streamlit コンポーネントは iframe 内で動くが、同一オリジンのため
    `window.parent.document` のボタンをラベル一致でクリックできる。
    """
    components.html(
        """
        <script>
        const doc = window.parent.document;
        const map = {ArrowLeft:'◀', ArrowUp:'▲', ArrowDown:'▼', ArrowRight:'▶',
                     '+':'＋', '=':'＋', '-':'－'};
        function clickByLabel(label){
            for (const b of doc.querySelectorAll('button')){
                if (b.innerText.trim() === label){ b.click(); return; }
            }
        }
        if (!window.parent.__nudgeBound){
            window.parent.__nudgeBound = true;
            doc.addEventListener('keydown', (e)=>{
                const t = e.target;
                if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA')) return;
                if (map[e.key]){ e.preventDefault(); clickByLabel(map[e.key]); }
            });
        }
        </script>
        """,
        height=0,
    )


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
    manual_scale = st.number_input(
        "拡大縮小率（1.0=等倍）", value=1.0, min_value=0.1, max_value=10.0,
        step=0.05, format="%.2f", disabled=not use_manual,
    )

col_a, col_b = st.columns(2)
with col_a:
    base_file = st.file_uploader("基準画像", type=list(SUPPORTED_EXTENSIONS), key="base")
with col_b:
    target_file = st.file_uploader("比較画像", type=list(SUPPORTED_EXTENSIONS), key="target")

run = st.button("▶ 実行", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# 実行時：入力と設定をセッションに保存（以降の再描画はここを参照する）
# ---------------------------------------------------------------------------
if run:
    if base_file is None or target_file is None:
        st.error("基準画像と比較画像の両方をアップロードしてください。")  # 仕様 7.1
        st.stop()

    st.session_state.inputs = {
        "base_bytes": base_file.getvalue(), "base_name": base_file.name,
        "target_bytes": target_file.getvalue(), "target_name": target_file.name,
        "method": method, "threshold": threshold,
        "use_gray": use_gray, "emphasize": emphasize,
        "denoise": denoise, "edge": edge, "enable_report": enable_report,
        "use_manual": use_manual, "offset_x": offset_x, "offset_y": offset_y,
        "manual_scale": manual_scale,
    }
    st.session_state.has_run = True
    _reset_nudge()  # 新しい実行のたびに微調整量をリセット


# ---------------------------------------------------------------------------
# 結果表示画面（仕様 8.2）
# ---------------------------------------------------------------------------
if not st.session_state.has_run:
    st.info("画像を2枚アップロードして「実行」を押してください。")
    st.stop()

cfg = st.session_state.inputs

try:
    base, target, base_p, result = _compute_alignment(
        cfg["base_bytes"], cfg["base_name"], cfg["target_bytes"], cfg["target_name"],
        cfg["method"], cfg["use_gray"], cfg["denoise"], cfg["edge"],
        cfg["use_manual"], cfg["offset_x"], cfg["offset_y"], cfg["manual_scale"],
    )
except ImageLoadError as e:
    st.error(str(e))
    st.stop()

if not cfg["use_manual"] and not result.success:
    st.warning(
        f"自動位置合わせに失敗しました: {result.message}\n"
        "下の矢印（またはキーボードの矢印キー）で手動調整できます。"
    )

# 自動（または手動）結果の上に、矢印・ズームによる微調整（手動ナッジ）を重ねる
nx, ny = st.session_state.nudge_x, st.session_state.nudge_y
ns = st.session_state.nudge_scale
if nx == 0 and ny == 0 and ns == 1.0:
    aligned = result.aligned
    valid_mask = result.valid_mask
else:
    nudged = manual_shift(base_p, result.aligned, nx, ny, scale=ns, mask_in=result.valid_mask)
    aligned = nudged.aligned
    valid_mask = nudged.valid_mask
total_x = result.offset_x + nx
total_y = result.offset_y + ny
total_scale = result.scale * ns

overlay = make_overlay(base_p, aligned)
# 重なり領域だけで差分率を評価（一部切り出し・縮小の非重複部分を除外）
diff = compute_diff(base_p, aligned, cfg["threshold"], emphasize=cfg["emphasize"], valid_mask=valid_mask)
verdict = judge(diff.diff_ratio)

# --- メトリクス
st.subheader("判定結果")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("X方向ずれ量", f"{total_x:.1f}", delta=f"{nx:+d}" if nx else None)
m2.metric("Y方向ずれ量", f"{total_y:.1f}", delta=f"{ny:+d}" if ny else None)
m3.metric("拡大縮小率", f"{total_scale:.3f}", delta=f"{(ns - 1) * 100:+.1f}%" if ns != 1.0 else None)
m4.metric("差分率", f"{diff.diff_ratio:.2f}%")
verdict_icon = {"OK": "✅ OK", "Warning": "⚠️ Warning", "NG": "❌ NG"}[verdict]
m5.metric("判定", verdict_icon)
st.caption(
    f"方式: {result.method} ／ マッチング数: {result.match_count} ／ "
    f"差分ピクセル数: {diff.diff_pixels} ／ 評価領域（重なり）: {diff.valid_ratio:.0f}% ／ "
    f"位置合わせ: {'成功' if result.success else '失敗'}"
)
if diff.valid_ratio < 99.5:
    st.caption(
        f"⚠️ 一部のみ重なっています（評価領域 {diff.valid_ratio:.0f}%）。"
        "差分率・判定は重なり部分のみで算出しています（グレー部分は評価対象外）。"
    )

# --- 微調整（矢印キー / ボタン）
with st.container(border=True):
    st.markdown(
        "**微調整** — 位置合わせ後の画像をずらし／拡大縮小して差分を再計算します。"
    )
    ctrl, zoom, info = st.columns([2, 1, 2])
    with ctrl:
        st.radio("移動量", (1, 5, 10), horizontal=True, key="nudge_step", format_func=lambda v: f"{v}px")
        _, up, _ = st.columns(3)
        up.button("▲", use_container_width=True, on_click=_nudge, args=(0, -1))
        left, center, right = st.columns(3)
        left.button("◀", use_container_width=True, on_click=_nudge, args=(-1, 0))
        center.button("⟳", use_container_width=True, on_click=_reset_nudge, help="微調整をリセット")
        right.button("▶", use_container_width=True, on_click=_nudge, args=(1, 0))
        _, down, _ = st.columns(3)
        down.button("▼", use_container_width=True, on_click=_nudge, args=(0, 1))
    with zoom:
        st.radio("刻み", list(ZOOM_STEPS), key="zoom_step_label", label_visibility="collapsed")
        st.button("＋", use_container_width=True, on_click=_nudge_zoom, args=(1,), help="拡大")
        st.button("－", use_container_width=True, on_click=_nudge_zoom, args=(-1,), help="縮小")
    with info:
        st.metric("微調整量 (X, Y)", f"({nx:+d}, {ny:+d}) px")
        st.metric("微調整ズーム", f"×{ns:.3f}")
        st.caption(
            "キーボードでも操作できます: 移動 ← ↑ ↓ → ／ 拡大縮小 + −"
            "（入力欄の編集中は無効）。⟳ でリセット。"
        )
_keyboard_bindings()

# --- 画像群
st.subheader("画像")
r1c1, r1c2, r1c3 = st.columns(3)
with r1c1:
    _show(base, "基準画像")
with r1c2:
    _show(target, "比較画像")
with r1c3:
    _show(aligned, "位置合わせ後画像（微調整反映）")

r2c1, r2c2 = st.columns(2)
with r2c1:
    _show(overlay, "重ね合わせ画像")
with r2c2:
    _show(diff.diff_image, "差分画像")

# --- レポート出力（仕様 7.7）
if cfg["enable_report"]:
    st.subheader("レポート出力")
    st.caption(
        f"現在の微調整 ({nx:+d}, {ny:+d}) px ／ ズーム ×{ns:.2f} を反映した状態で出力します。"
        "矢印・ズームで動かすと内容も追従します。"
    )
    # 微調整を反映した最終的なずれ量・拡大率をレポートへ（result は上書きしない）
    adjusted = nx or ny or ns != 1.0
    report_result = AlignResult(
        aligned=aligned,
        offset_x=total_x,
        offset_y=total_y,
        match_count=result.match_count,
        success=result.success,
        method=result.method + ("（微調整あり）" if adjusted else ""),
        scale=total_scale,
    )
    row = build_report_row(
        cfg["base_name"], cfg["target_name"], report_result, diff, datetime.now(),
        nudge_x=nx, nudge_y=ny, nudge_scale=ns,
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
    d4.download_button("位置合わせ後PNG", to_png_bytes(aligned), f"aligned_{ts}.png", "image/png")
