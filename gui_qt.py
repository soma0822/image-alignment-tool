"""ネイティブGUI（PySide6）最小プロトタイプ。

src/ のロジック（読み込み・前処理・位置合わせ・差分）をそのまま再利用し、
ブラウザ不要のデスクトップアプリとして動かす検証用。実行後はキーボードの
矢印キーで1px単位の微調整、+ / - で拡大縮小の微調整ができる。

    起動:  python gui_qt.py
"""
from __future__ import annotations

import sys

import cv2
import numpy as np
from PySide6.QtCore import Qt, QEvent
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from src.aligner import align, manual_shift
from src.diff_detector import compute_diff, make_overlay
from src.image_loader import ImageLoadError, load_image_from_path
from src.utils import ALIGN_METHODS, DEFAULT_DIFF_THRESHOLD, judge

THUMB = 300  # サムネイル1枚の最大表示サイズ(px)
NUDGE_SCALE_STEP = 0.02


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


class ImagePanel(QWidget):
    """タイトル付きの画像表示枠。"""

    def __init__(self, title: str):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        self.caption = QLabel(title)
        self.caption.setAlignment(Qt.AlignCenter)
        self.view = QLabel("—")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(THUMB, THUMB)
        self.view.setStyleSheet("background:#1e1e1e; border:1px solid #444;")
        layout.addWidget(self.caption)
        layout.addWidget(self.view, 1)

    def set_image(self, image: np.ndarray | None, title: str | None = None) -> None:
        if title is not None:
            self.caption.setText(title)
        if image is None:
            self.view.setText("—")
            self.view.setPixmap(QPixmap())
        else:
            self.view.setPixmap(to_pixmap(image))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("画像位置合わせ・差分検出ツール（ネイティブ版プロト）")

        # 状態
        self.base_path: str | None = None
        self.target_path: str | None = None
        self.base_p: np.ndarray | None = None    # 前処理後の基準画像
        self.result = None                       # 自動/手動位置合わせ結果(AlignResult)
        self.nx = 0
        self.ny = 0
        self.ns = 1.0

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # --- 操作バー
        bar = QHBoxLayout()
        self.btn_base = QPushButton("基準画像を開く…")
        self.btn_target = QPushButton("比較画像を開く…")
        self.btn_base.clicked.connect(lambda: self._pick("base"))
        self.btn_target.clicked.connect(lambda: self._pick("target"))
        self.method = QComboBox()
        self.method.addItems(ALIGN_METHODS)
        self.emphasize = QCheckBox("差分強調")
        self.emphasize.setChecked(True)
        self.btn_run = QPushButton("▶ 実行")
        self.btn_run.clicked.connect(self.run)
        bar.addWidget(self.btn_base)
        bar.addWidget(self.btn_target)
        bar.addWidget(QLabel("方式:"))
        bar.addWidget(self.method)
        bar.addWidget(self.emphasize)
        bar.addStretch(1)
        bar.addWidget(self.btn_run)
        root.addLayout(bar)

        # --- しきい値
        thr = QHBoxLayout()
        self.threshold = QSlider(Qt.Horizontal)
        self.threshold.setRange(0, 255)
        self.threshold.setValue(DEFAULT_DIFF_THRESHOLD)
        self.thr_label = QLabel(f"差分しきい値: {DEFAULT_DIFF_THRESHOLD}")
        self.threshold.valueChanged.connect(
            lambda v: (self.thr_label.setText(f"差分しきい値: {v}"), self._refresh())
        )
        thr.addWidget(self.thr_label)
        thr.addWidget(self.threshold, 1)
        root.addLayout(thr)

        # --- 画像グリッド（2行3列）
        grid = QGridLayout()
        self.p_base = ImagePanel("基準画像")
        self.p_target = ImagePanel("比較画像")
        self.p_aligned = ImagePanel("位置合わせ後")
        self.p_overlay = ImagePanel("重ね合わせ")
        self.p_diff = ImagePanel("差分")
        grid.addWidget(self.p_base, 0, 0)
        grid.addWidget(self.p_target, 0, 1)
        grid.addWidget(self.p_aligned, 0, 2)
        grid.addWidget(self.p_overlay, 1, 0)
        grid.addWidget(self.p_diff, 1, 1)
        # 1,2 は操作ヒント
        hint = QLabel(
            "実行後:\n"
            "← ↑ ↓ →  位置を微調整(1px)\n"
            "+ / -      拡大 / 縮小\n"
            "R          リセット"
        )
        hint.setAlignment(Qt.AlignCenter)
        hint.setStyleSheet("color:#aaa;")
        grid.addWidget(hint, 1, 2)
        root.addLayout(grid, 1)

        # --- ステータス
        self.status = self.statusBar()
        self.status.showMessage("画像を2枚開いて「実行」を押してください。")

        # キー入力をウィンドウで確実に拾うためアプリ全体のイベントフィルタを使う
        QApplication.instance().installEventFilter(self)
        self.resize(960, 760)

    # ------------------------------------------------------------------ 入力
    def _pick(self, which: str) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "画像を選択", "", "画像 (*.png *.jpg *.jpeg *.bmp)"
        )
        if not path:
            return
        try:
            img = load_image_from_path(path)
        except ImageLoadError as e:
            self.status.showMessage(str(e))
            return
        if which == "base":
            self.base_path = path
            self.p_base.set_image(img, f"基準画像: {path.split('/')[-1]}")
        else:
            self.target_path = path
            self.p_target.set_image(img, f"比較画像: {path.split('/')[-1]}")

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

        # 前処理は最小プロトでは省略（src.preprocess も流用可能）
        self.base_p = base
        self.result = align(base, target, self.method.currentText())
        self.nx = self.ny = 0
        self.ns = 1.0
        if not self.result.success:
            self.status.showMessage(
                f"自動位置合わせ失敗: {self.result.message} — 矢印キーで手動調整できます。"
            )
        self._refresh()

    # ------------------------------------------------------------------ 再描画
    def _refresh(self) -> None:
        if self.result is None or self.base_p is None:
            return
        base_p = self.base_p
        if self.nx == 0 and self.ny == 0 and self.ns == 1.0:
            aligned = self.result.aligned
        else:
            aligned = manual_shift(base_p, self.result.aligned, self.nx, self.ny, scale=self.ns).aligned

        overlay = make_overlay(base_p, aligned)
        diff = compute_diff(base_p, aligned, self.threshold.value(), emphasize=self.emphasize.isChecked())
        verdict = judge(diff.diff_ratio)

        self.p_aligned.set_image(aligned, "位置合わせ後（微調整反映）")
        self.p_overlay.set_image(overlay)
        self.p_diff.set_image(diff.diff_image)

        tx = self.result.offset_x + self.nx
        ty = self.result.offset_y + self.ny
        ts = self.result.scale * self.ns
        self.status.showMessage(
            f"ずれ X={tx:.1f} Y={ty:.1f} ／ 倍率={ts:.3f} ／ "
            f"微調整=({self.nx:+d},{self.ny:+d}, x{self.ns:.2f}) ／ "
            f"差分率={diff.diff_ratio:.2f}% ／ 判定={verdict}"
        )

    # ------------------------------------------------------------------ キー操作
    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.KeyPress and self.result is not None:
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
                self.ns = round(min(10.0, self.ns + NUDGE_SCALE_STEP), 3)
            elif key == Qt.Key_Minus:
                self.ns = round(max(0.1, self.ns - NUDGE_SCALE_STEP), 3)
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
