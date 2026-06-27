"""デモ用サンプル画像を生成する（samples/base.png, target.png）。

target.png は base.png をわずかに平行移動し、差分箇所を1つ加えたもの。
    python samples/make_samples.py
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    rng = np.random.default_rng(42)
    w, h = 480, 360
    base = np.full((h, w, 3), 245, np.uint8)
    for _ in range(60):
        x, y = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        color = tuple(int(c) for c in rng.integers(0, 220, 3))
        cv2.rectangle(base, (x, y), (x + 30, y + 30), color, -1)
    cv2.putText(base, "BASE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)

    # 平行移動（dx=8, dy=-5）
    m = np.float32([[1, 0, 8], [0, 1, -5]])
    target = cv2.warpAffine(base, m, (w, h), borderValue=(245, 245, 245))
    # 差分箇所を1つ追加
    cv2.circle(target, (360, 260), 28, (0, 0, 255), -1)

    cv2.imwrite(os.path.join(HERE, "base.png"), base)
    cv2.imwrite(os.path.join(HERE, "target.png"), target)
    print("wrote samples/base.png, samples/target.png")


if __name__ == "__main__":
    main()
