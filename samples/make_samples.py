"""デモ用サンプル画像を生成する。

base.png を元に、位置合わせ・差分検出の各ケースを試せる比較画像を出力する。

    python samples/make_samples.py

生成物:
    base.png          基準画像
    target.png        平行移動 + 差分（基本ケース）
    target_scaled.png 縮尺違い（拡大）+ 平行移動 + 差分（サイズも異なる）
    target_crop.png   一部を切り出して拡大 + 差分（部分一致・ズーム）
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WHITE = (245, 245, 245)


def make_base(w: int = 480, h: int = 360) -> np.ndarray:
    """ランダムな矩形と文字を並べた基準画像を作る（再現性のため乱数固定）。"""
    rng = np.random.default_rng(42)
    base = np.full((h, w, 3), 245, np.uint8)
    for _ in range(60):
        x, y = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        color = tuple(int(c) for c in rng.integers(0, 220, 3))
        cv2.rectangle(base, (x, y), (x + 30, y + 30), color, -1)
    cv2.putText(base, "BASE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    return base


def _translate(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    h, w = img.shape[:2]
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (w, h), borderValue=WHITE)


def make_target(base: np.ndarray) -> np.ndarray:
    """平行移動 + 差分（基本ケース）。"""
    target = _translate(base, 8, -5)
    cv2.circle(target, (360, 260), 28, (0, 0, 255), -1)  # 差分箇所
    return target


def make_target_scaled(base: np.ndarray, scale: float = 1.25) -> np.ndarray:
    """縮尺違い（拡大）+ 平行移動 + 差分。base とサイズも異なる。"""
    h, w = base.shape[:2]
    scaled = cv2.resize(base, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    scaled = _translate(scaled, 12, 7)
    cv2.rectangle(scaled, (120, 90), (175, 145), (255, 0, 0), -1)  # 差分箇所
    return scaled


def make_target_crop(base: np.ndarray, zoom: float = 1.4) -> np.ndarray:
    """base の一部を切り出して拡大 + 差分（部分一致・ズーム）。"""
    h, w = base.shape[:2]
    x0, y0, cw, ch = 80, 60, 300, 220
    crop = base[y0:y0 + ch, x0:x0 + cw]
    cropped = cv2.resize(crop, (int(cw * zoom), int(ch * zoom)), interpolation=cv2.INTER_LINEAR)
    cv2.circle(cropped, (200, 160), 24, (0, 200, 0), -1)  # 差分箇所
    return cropped


def main() -> None:
    base = make_base()
    outputs = {
        "base.png": base,
        "target.png": make_target(base),
        "target_scaled.png": make_target_scaled(base),
        "target_crop.png": make_target_crop(base),
    }
    for name, img in outputs.items():
        cv2.imwrite(os.path.join(HERE, name), img)
    print("wrote: " + ", ".join(f"samples/{n} {img.shape[1]}x{img.shape[0]}" for n, img in outputs.items()))


if __name__ == "__main__":
    main()
