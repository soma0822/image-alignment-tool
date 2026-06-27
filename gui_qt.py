"""ネイティブGUI（PySide6）版。

src/ のロジック（読み込み・前処理・位置合わせ・差分・レポート）を再利用した
ブラウザ不要のデスクトップアプリ。実行後はキーボード/マウスで微調整できる。

    起動:  python gui_qt.py

操作:
    ← ↑ ↓ →      位置を微調整(1px)
    + / -          拡大 / 縮小
    R              微調整をリセット
    位置合わせ後画像を ドラッグ で移動 / ホイール で拡大縮小
"""
from __future__ import annotations

import os
import sys
from datetime import datetime

import cv2
import numpy as np
from PySide6.QtCore import Qt, QEvent
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.aligner import align, manual_shift
from src.diff_detector import compute_diff, make_overlay
from src.image_loader import (
    ImageLoadError,
    is_supported_extension,
    load_image_from_path,
    preprocess,
)
from src.report_generator import (
    build_report_row,
    to_csv_bytes,
    to_excel_bytes,
    to_png_bytes,
)
from src.utils import ALIGN_METHODS, AlignResult, DEFAULT_DIFF_THRESHOLD, judge

THUMB = 300  # サムネイル1枚の最大表示サイズ(px)
# 拡大縮小の刻み候補（表示ラベル, 倍率）。細かい調整ができるよう小さい刻みも用意。
ZOOM_STEPS = [("0.1%", 0.001), ("0.5%", 0.005), ("1%", 0.01), ("2%", 0.02), ("5%", 0.05)]
ZOOM_DEFAULT_INDEX = 2  # 既定 1%


def to_pixmap(image: np.ndarray, max_size: int = THUMB) -> QPixmap:
    """OpenCV(BGR/グレースケール) ndarray を QPixmap に変換（アスペクト比維持）。"""
    if image.ndim == 2:
        h, w = image.shape
        qimg = QImage(np.ascontiguousarray(image).data, w, h, w, QImage.Format_Grayscale8)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimg = QImage(np.ascontiguousarray(rgb).data, w, h, w * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy()).scaled(
        max_size, max_size, Qt.KeepAspectRatio, Qt.SmoothTransformation
    )


def image_paths_from_mime(mime) -> list[str]:
    """ドラッグ&ドロップの mimeData から、対応形式のローカル画像パスを取り出す。"""
    paths = []
    if mime.hasUrls():
        for url in mime.urls():
            p = url.toLocalFile()
            if p and is_supported_extension(p):
                paths.append(p)
    return paths


class ImagePanel(QWidget):
    """タイトル付きの画像表示枠。

    interactive=True のとき、ドラッグ移動・ホイールズームを owner に通知する。
    """

    _STYLE_NORMAL = "background:#1e1e1e; border:1px solid #444;"
    _STYLE_HOVER = "background:#26323a; border:2px dashed #4a90d9;"

    def __init__(
        self,
        title: str,
        owner: "MainWindow | None" = None,
        interactive: bool = False,
        drop_slot: str | None = None,
    ):
        super().__init__()
        self._owner = owner
        self._interactive = interactive
        self._drop_slot = drop_slot  # "base" / "target" / None（ファイルドロップ先）
        self._orig_wh: tuple[int, int] | None = None  # 元画像の (w, h)
        self._disp_wh: tuple[int, int] = (THUMB, THUMB)  # 表示中pixmapの (w, h)
        self._drag_origin = None  # (mouse_pos, start_nx, start_ny)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        self.caption = QLabel(title)
        self.caption.setAlignment(Qt.AlignCenter)
        self.view = QLabel("—" if not drop_slot else "クリックまたは画像をドロップ")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setWordWrap(True)
        self.view.setMinimumSize(THUMB, THUMB)
        self.view.setStyleSheet(self._STYLE_NORMAL)
        layout.addWidget(self.caption)
        layout.addWidget(self.view, 1)

        if interactive:
            self.view.setCursor(Qt.OpenHandCursor)
            self.view.installEventFilter(self)
        if drop_slot:
            self.setAcceptDrops(True)

    def set_image(self, image: np.ndarray | None, title: str | None = None) -> None:
        if title is not None:
            self.caption.setText(title)
        if image is None:
            self.view.setText("—")
            self.view.setPixmap(QPixmap())
            self._orig_wh = None
            return
        h, w = image.shape[:2]
        self._orig_wh = (w, h)
        pm = to_pixmap(image)
        self._disp_wh = (pm.width(), pm.height())
        self.view.setPixmap(pm)

    # ---- ファイルのクリック選択 / ドラッグ&ドロップ
    def mousePressEvent(self, event):
        if self._drop_slot and self._owner is not None and event.button() == Qt.LeftButton:
            self._owner.pick(self._drop_slot)
        super().mousePressEvent(event)

    def dragEnterEvent(self, event):
        if self._drop_slot and image_paths_from_mime(event.mimeData()):
            event.acceptProposedAction()
            self.view.setStyleSheet(self._STYLE_HOVER)

    def dragLeaveEvent(self, event):
        self.view.setStyleSheet(self._STYLE_NORMAL)

    def dropEvent(self, event):
        self.view.setStyleSheet(self._STYLE_NORMAL)
        paths = image_paths_from_mime(event.mimeData())
        if paths and self._owner is not None:
            event.acceptProposedAction()
            self._owner.load_dropped(self._drop_slot, paths)

    # ---- ドラッグ移動 / ホイールズーム
    def eventFilter(self, obj, event):
        if not self._interactive or self._owner is None or self._orig_wh is None:
            return super().eventFilter(obj, event)
        et = event.type()
        if et == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            self.view.setCursor(Qt.ClosedHandCursor)
            self._drag_origin = (event.position(), self._owner.nx, self._owner.ny)
            return True
        if et == QEvent.MouseMove and self._drag_origin is not None:
            start_pos, snx, sny = self._drag_origin
            ratio_x = self._orig_wh[0] / max(1, self._disp_wh[0])
            ratio_y = self._orig_wh[1] / max(1, self._disp_wh[1])
            d = event.position() - start_pos
            self._owner.set_nudge(
                snx + round(d.x() * ratio_x), sny + round(d.y() * ratio_y)
            )
            return True
        if et == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            self.view.setCursor(Qt.OpenHandCursor)
            self._drag_origin = None
            return True
        if et == QEvent.Wheel:
            self._owner.zoom(1 if event.angleDelta().y() > 0 else -1)
            return True
        return super().eventFilter(obj, event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("画像位置合わせ・差分検出ツール")

        # 状態
        self.base_path: str | None = None
        self.target_path: str | None = None
        self.base_orig = None
        self.target_orig = None
        self.base_p: np.ndarray | None = None  # 前処理後の基準画像
        self.result: AlignResult | None = None
        self.aligned: np.ndarray | None = None
        self.diff = None
        self.nx = 0
        self.ny = 0
        self.ns = 1.0

        central = QWidget()
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.addLayout(self._build_controls(), 0)
        outer.addLayout(self._build_images(), 1)

        self.status = self.statusBar()
        self.status.showMessage("画像を2枚（クリック選択 / ドラッグ&ドロップ）読み込んで「実行」を押してください。")

        QApplication.instance().installEventFilter(self)
        self.setAcceptDrops(True)  # ウィンドウ全体でもファイルドロップを受け付ける
        self.resize(1100, 780)

    # ------------------------------------------------------------------ UI構築
    def _build_controls(self) -> QVBoxLayout:
        col = QVBoxLayout()

        self.btn_base = QPushButton("基準画像を開く…")
        self.btn_target = QPushButton("比較画像を開く…")
        self.btn_base.clicked.connect(lambda: self.pick("base"))
        self.btn_target.clicked.connect(lambda: self.pick("target"))
        col.addWidget(self.btn_base)
        col.addWidget(self.btn_target)

        col.addWidget(QLabel("位置合わせ方式"))
        self.method = QComboBox()
        self.method.addItems(ALIGN_METHODS)
        col.addWidget(self.method)

        col.addWidget(QLabel("拡大縮小の刻み（+ - / ホイール）"))
        self.zoom_step = QComboBox()
        for label, value in ZOOM_STEPS:
            self.zoom_step.addItem(label, value)
        self.zoom_step.setCurrentIndex(ZOOM_DEFAULT_INDEX)
        col.addWidget(self.zoom_step)

        self.thr_label = QLabel(f"差分しきい値: {DEFAULT_DIFF_THRESHOLD}")
        col.addWidget(self.thr_label)
        self.threshold = QSlider(Qt.Horizontal)
        self.threshold.setRange(0, 255)
        self.threshold.setValue(DEFAULT_DIFF_THRESHOLD)
        self.threshold.valueChanged.connect(
            lambda v: (self.thr_label.setText(f"差分しきい値: {v}"), self._refresh())
        )
        col.addWidget(self.threshold)

        # 前処理
        pp = QGroupBox("前処理")
        pl = QVBoxLayout(pp)
        self.cb_gray = QCheckBox("グレースケール変換")
        self.cb_denoise = QCheckBox("ノイズ低減")
        self.cb_edge = QCheckBox("エッジ強調")
        self.cb_emphasize = QCheckBox("差分強調表示")
        self.cb_emphasize.setChecked(True)
        self.cb_emphasize.stateChanged.connect(lambda _: self._refresh())
        for w in (self.cb_gray, self.cb_denoise, self.cb_edge, self.cb_emphasize):
            pl.addWidget(w)
        col.addWidget(pp)

        # 手動補正
        mg = QGroupBox("手動補正（任意）")
        ml = QGridLayout(mg)
        self.cb_manual = QCheckBox("自動の代わりに手動補正を使う")
        self.cb_manual.stateChanged.connect(self._toggle_manual)
        ml.addWidget(self.cb_manual, 0, 0, 1, 2)
        self.sp_ox = QSpinBox()
        self.sp_ox.setRange(-9999, 9999)
        self.sp_oy = QSpinBox()
        self.sp_oy.setRange(-9999, 9999)
        self.sp_scale = QDoubleSpinBox()
        self.sp_scale.setRange(0.1, 10.0)
        self.sp_scale.setSingleStep(0.05)
        self.sp_scale.setValue(1.0)
        ml.addWidget(QLabel("X"), 1, 0)
        ml.addWidget(self.sp_ox, 1, 1)
        ml.addWidget(QLabel("Y"), 2, 0)
        ml.addWidget(self.sp_oy, 2, 1)
        ml.addWidget(QLabel("倍率"), 3, 0)
        ml.addWidget(self.sp_scale, 3, 1)
        col.addWidget(mg)
        self._toggle_manual()

        self.btn_run = QPushButton("▶ 実行")
        self.btn_run.clicked.connect(self.run)
        col.addWidget(self.btn_run)

        # レポート出力
        rg = QGroupBox("レポート出力")
        rl = QVBoxLayout(rg)
        self.btn_csv = QPushButton("CSV を保存…")
        self.btn_xlsx = QPushButton("Excel を保存…")
        self.btn_diff_png = QPushButton("差分画像PNG を保存…")
        self.btn_aligned_png = QPushButton("位置合わせ後PNG を保存…")
        self.btn_csv.clicked.connect(lambda: self._save_report("csv"))
        self.btn_xlsx.clicked.connect(lambda: self._save_report("xlsx"))
        self.btn_diff_png.clicked.connect(lambda: self._save_report("diff_png"))
        self.btn_aligned_png.clicked.connect(lambda: self._save_report("aligned_png"))
        self._report_buttons = (self.btn_csv, self.btn_xlsx, self.btn_diff_png, self.btn_aligned_png)
        for b in self._report_buttons:
            b.setEnabled(False)
            rl.addWidget(b)
        col.addWidget(rg)

        hint = QLabel(
            "画像は枠へドラッグ&ドロップ、またはクリックで選択\n"
            "← ↑ ↓ → 移動 ／ + - 拡大縮小 ／ R リセット\n"
            "位置合わせ後画像: ドラッグ移動・ホイールズーム"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#aaa; font-size:11px;")
        col.addWidget(hint)
        col.addStretch(1)

        wrap = QWidget()
        wrap.setLayout(col)
        wrap.setFixedWidth(280)
        outer = QVBoxLayout()
        outer.addWidget(wrap)
        return outer

    def _build_images(self) -> QGridLayout:
        grid = QGridLayout()
        self.p_base = ImagePanel("基準画像", owner=self, drop_slot="base")
        self.p_target = ImagePanel("比較画像", owner=self, drop_slot="target")
        self.p_aligned = ImagePanel("位置合わせ後", owner=self, interactive=True)
        self.p_overlay = ImagePanel("重ね合わせ")
        self.p_diff = ImagePanel("差分")
        grid.addWidget(self.p_base, 0, 0)
        grid.addWidget(self.p_target, 0, 1)
        grid.addWidget(self.p_aligned, 0, 2)
        grid.addWidget(self.p_overlay, 1, 0)
        grid.addWidget(self.p_diff, 1, 1)

        self.metrics = QLabel("—")
        self.metrics.setAlignment(Qt.AlignCenter)
        self.metrics.setFrameShape(QFrame.StyledPanel)
        self.metrics.setStyleSheet("font-size:13px; padding:8px;")
        grid.addWidget(self.metrics, 1, 2)
        return grid

    # ------------------------------------------------------------------ 入力
    def _toggle_manual(self) -> None:
        on = self.cb_manual.isChecked()
        for w in (self.sp_ox, self.sp_oy, self.sp_scale):
            w.setEnabled(on)

    def pick(self, which: str) -> None:
        """ファイル選択ダイアログでスロット which に画像を読み込む。"""
        path, _ = QFileDialog.getOpenFileName(
            self, "画像を選択", "", "画像 (*.png *.jpg *.jpeg *.bmp)"
        )
        if path:
            self._set_image_file(which, path)

    def _set_image_file(self, which: str, path: str) -> bool:
        """スロット which（base/target）にファイルを読み込んで表示する。"""
        try:
            img = load_image_from_path(path)
        except (ImageLoadError, OSError) as e:
            self.status.showMessage(f"読み込めませんでした: {os.path.basename(path)}（{e}）")
            return False
        name = os.path.basename(path)
        if which == "base":
            self.base_path, self.base_orig = path, img
            self.p_base.set_image(img, f"基準画像: {name}")
        else:
            self.target_path, self.target_orig = path, img
            self.p_target.set_image(img, f"比較画像: {name}")
        self.status.showMessage(f"読み込み: {name} → {'基準' if which == 'base' else '比較'}画像")
        return True

    def load_dropped(self, slot: str, paths: list[str]) -> None:
        """枠へのドロップ: 1枚目をその枠へ、2枚目があれば反対の枠へ割り当てる。"""
        other = "target" if slot == "base" else "base"
        for path, target_slot in zip(paths, (slot, other)):
            self._set_image_file(target_slot, path)

    def _distribute_dropped(self, paths: list[str]) -> None:
        """ウィンドウ余白へのドロップ: 空いている枠（なければ基準→比較）へ順に割り当てる。"""
        slots = [s for s, p in (("base", self.base_path), ("target", self.target_path)) if p is None]
        if not slots:
            slots = ["base", "target"]
        for path, slot in zip(paths, slots):
            self._set_image_file(slot, path)

    # ---- ウィンドウ全体でのファイルドロップ
    def dragEnterEvent(self, event):
        if image_paths_from_mime(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = image_paths_from_mime(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self._distribute_dropped(paths)

    # ------------------------------------------------------------------ 実行
    def run(self) -> None:
        if not self.base_path or not self.target_path:
            self.status.showMessage("基準画像と比較画像の両方を開いてください。")
            return
        try:
            base = load_image_from_path(self.base_path)
            target = load_image_from_path(self.target_path)
        except ImageLoadError as e:
            self.status.showMessage(str(e))
            return

        gray, denoise, edge = self.cb_gray.isChecked(), self.cb_denoise.isChecked(), self.cb_edge.isChecked()
        self.base_orig, self.target_orig = base, target
        self.base_p = preprocess(base, grayscale=gray, denoise=denoise, edge_enhance=edge)
        target_p = preprocess(target, grayscale=gray, denoise=denoise, edge_enhance=edge)

        if self.cb_manual.isChecked():
            self.result = manual_shift(
                self.base_p, target_p, self.sp_ox.value(), self.sp_oy.value(), scale=self.sp_scale.value()
            )
        else:
            self.result = align(self.base_p, target_p, self.method.currentText())

        self.nx = self.ny = 0
        self.ns = 1.0
        self.p_base.set_image(base, f"基準画像: {os.path.basename(self.base_path)}")
        self.p_target.set_image(target, f"比較画像: {os.path.basename(self.target_path)}")
        if not self.cb_manual.isChecked() and not self.result.success:
            self.status.showMessage(f"自動位置合わせ失敗: {self.result.message} — 矢印キー/ドラッグで手動調整できます。")
        for b in self._report_buttons:
            b.setEnabled(True)
        self._refresh()

    # ------------------------------------------------------------------ 微調整
    def set_nudge(self, nx: int, ny: int) -> None:
        self.nx, self.ny = nx, ny
        self._refresh()

    def _apply_zoom(self, direction: int) -> None:
        """選択中の刻みで倍率を更新する（0.1〜10倍にクランプ）。"""
        step = self.zoom_step.currentData()
        self.ns = round(min(10.0, max(0.1, self.ns + direction * step)), 4)

    def zoom(self, direction: int) -> None:
        self._apply_zoom(direction)
        self._refresh()

    def reset_nudge(self) -> None:
        self.nx = self.ny = 0
        self.ns = 1.0
        self._refresh()

    # ------------------------------------------------------------------ 再描画
    def _refresh(self) -> None:
        if self.result is None or self.base_p is None:
            return
        if self.nx == 0 and self.ny == 0 and self.ns == 1.0:
            self.aligned = self.result.aligned
            valid_mask = self.result.valid_mask
        else:
            nudged = manual_shift(
                self.base_p, self.result.aligned, self.nx, self.ny, scale=self.ns, mask_in=self.result.valid_mask
            )
            self.aligned = nudged.aligned
            valid_mask = nudged.valid_mask

        overlay = make_overlay(self.base_p, self.aligned)
        # 重なり領域だけで差分率を評価（一部切り出し・縮小の非重複部分を除外）
        self.diff = compute_diff(
            self.base_p, self.aligned, self.threshold.value(),
            emphasize=self.cb_emphasize.isChecked(), valid_mask=valid_mask,
        )
        verdict = judge(self.diff.diff_ratio)

        self.p_aligned.set_image(self.aligned, "位置合わせ後（微調整反映）")
        self.p_overlay.set_image(overlay, "重ね合わせ")
        self.p_diff.set_image(self.diff.diff_image, "差分")

        tx = self.result.offset_x + self.nx
        ty = self.result.offset_y + self.ny
        ts = self.result.scale * self.ns
        icon = {"OK": "✅ OK", "Warning": "⚠️ Warning", "NG": "❌ NG"}[verdict]
        overlap_note = "" if self.diff.valid_ratio >= 99.5 else f"\n（重なり {self.diff.valid_ratio:.0f}% のみ評価）"
        self.metrics.setText(
            f"判定: {icon}\n\n"
            f"X方向ずれ: {tx:.1f}\nY方向ずれ: {ty:.1f}\n倍率: {ts:.3f}\n\n"
            f"微調整: ({self.nx:+d}, {self.ny:+d}), ×{self.ns:.3f}\n"
            f"差分率: {self.diff.diff_ratio:.2f}%{overlap_note}\n差分px: {self.diff.diff_pixels}"
        )
        self.status.showMessage(
            f"方式={self.result.method} ／ マッチング数={self.result.match_count} ／ "
            f"評価領域={self.diff.valid_ratio:.0f}% ／ "
            f"位置合わせ={'成功' if self.result.success else '失敗'}"
        )

    # ------------------------------------------------------------------ レポート保存
    def _save_report(self, kind: str) -> None:
        if self.result is None or self.diff is None or self.aligned is None:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        specs = {
            "csv": (f"report_{ts}.csv", "CSV (*.csv)"),
            "xlsx": (f"report_{ts}.xlsx", "Excel (*.xlsx)"),
            "diff_png": (f"diff_{ts}.png", "PNG (*.png)"),
            "aligned_png": (f"aligned_{ts}.png", "PNG (*.png)"),
        }
        default_name, filt = specs[kind]
        path, _ = QFileDialog.getSaveFileName(self, "保存先を選択", default_name, filt)
        if not path:
            return

        if kind in ("csv", "xlsx"):
            report_result = AlignResult(
                aligned=self.aligned,
                offset_x=self.result.offset_x + self.nx,
                offset_y=self.result.offset_y + self.ny,
                match_count=self.result.match_count,
                success=self.result.success,
                method=self.result.method + ("（微調整あり）" if (self.nx or self.ny or self.ns != 1.0) else ""),
                scale=self.result.scale * self.ns,
            )
            row = build_report_row(
                os.path.basename(self.base_path), os.path.basename(self.target_path),
                report_result, self.diff, datetime.now(),
                nudge_x=self.nx, nudge_y=self.ny, nudge_scale=self.ns,
            )
            data = to_csv_bytes(row) if kind == "csv" else to_excel_bytes(row)
        elif kind == "diff_png":
            data = to_png_bytes(self.diff.diff_image)
        else:
            data = to_png_bytes(self.aligned)

        with open(path, "wb") as f:
            f.write(data)
        self.status.showMessage(f"保存しました: {path}")

    # ------------------------------------------------------------------ キー操作
    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.KeyPress and self.result is not None:
            focus = QApplication.focusWidget()
            if isinstance(focus, (QSpinBox, QDoubleSpinBox)):
                return super().eventFilter(obj, event)
            key = event.key()
            handled = True
            if key == Qt.Key_Left:
                self.nx -= 1
            elif key == Qt.Key_Right:
                self.nx += 1
            elif key == Qt.Key_Up:
                self.ny -= 1
            elif key == Qt.Key_Down:
                self.ny += 1
            elif key in (Qt.Key_Plus, Qt.Key_Equal):
                self._apply_zoom(1)
            elif key == Qt.Key_Minus:
                self._apply_zoom(-1)
            elif key == Qt.Key_R:
                self.nx = self.ny = 0
                self.ns = 1.0
            else:
                handled = False
            if handled:
                self._refresh()
                return True
        return super().eventFilter(obj, event)


def main() -> None:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
