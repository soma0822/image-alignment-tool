# 画像位置合わせ・差分検出支援ツール

2枚の画像間の位置ずれを補正し、差分を可視化する画像評価支援ツールです。

OpenCV による特徴点検出やテンプレートマッチングを用いて、比較画像を基準画像に合わせて補正し、位置合わせ後の画像・重ね合わせ画像・差分画像を出力します。画像評価業務において、わずかな位置ずれによる誤検出や目視確認の負担を軽減することを目的に作成しました。

## 主な機能

- 画像アップロード（基準画像 / 比較画像、PNG/JPG/JPEG/BMP対応）
- 前処理（グレースケール変換 / ノイズ低減 / エッジ強調）
- 自動位置合わせ（ORB / AKAZE / テンプレートマッチング / 位相相関）
- 拡大縮小の自動補正（特徴点・マルチスケールテンプレートで倍率を推定。サイズ違い・一部切り取りにも対応）
- 手動補正（自動失敗時に X/Y オフセット・拡大縮小率を指定）
- 実行後の微調整（キーボードの矢印キー ← ↑ ↓ → / 画面の矢印ボタンで1px単位にずらす。+ − キーで拡大縮小して差分を再計算）
- 重ね合わせ画像・差分画像の生成と可視化
- 差分率による OK / Warning / NG 判定
- レポート出力（CSV / Excel / PNG）

## セットアップ

```bash
cd image-alignment-tool
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 起動

### Web版（Streamlit）

```bash
streamlit run app.py
```

ブラウザで開いたら、基準画像と比較画像をアップロードし「実行」を押してください。

### ネイティブGUI版（PySide6・プロト）

ブラウザ不要のデスクトップアプリ版。共通ロジック（`src/`）をそのまま再利用しています。

```bash
pip install -r requirements-gui.txt
python gui_qt.py
```

画像は **枠へのドラッグ&ドロップ**（またはクリック / 「画像を開く」ボタン）で読み込めます。基準枠・比較枠それぞれにドロップでき、2枚まとめてドロップすると空いている枠へ自動で振り分けます。

実行後はキーボード/マウスで微調整できます。

- `← ↑ ↓ →` … 位置を1px移動
- `+ / -` … 拡大 / 縮小
- `R` … 微調整をリセット
- 位置合わせ後画像を **ドラッグで移動**・**ホイールでズーム**

前処理（グレースケール / ノイズ低減 / エッジ強調）・手動補正・レポート出力（CSV / Excel / PNG）に対応しています。

### 単体アプリ（.app / .exe）にする

Python を入れていない人にも配れるよう、ダブルクリックで起動できる単体アプリにまとめられます。

```bash
pip install -r requirements-build.txt
pyinstaller ImageAlignTool.spec
```

ビルドが終わると `dist/` に成果物ができます。

- macOS: `dist/ImageAlignTool.app`
- Windows: `dist/ImageAlignTool/` 内の `ImageAlignTool.exe`

このアプリ単体で動くので、配布先に Python は不要です（アプリ容量は数百MB程度）。

> 補足: Windows 版は Windows 上で、macOS 版は Mac 上でビルドしてください（OS をまたいだビルドはできません）。

## サンプル画像の生成

```bash
python samples/make_samples.py
```

`samples/` に以下を生成します。基準画像 `base.png` に対して、用途別の比較画像を出力します。

| ファイル | 内容 |
| --- | --- |
| `base.png` | 基準画像 |
| `target.png` | 平行移動 + 差分（基本ケース） |
| `target_scaled.png` | 縮尺違い（拡大）+ 平行移動 + 差分（サイズも異なる） |
| `target_crop.png` | 一部を切り出して拡大 + 差分（部分一致・ズーム） |

## テスト

```bash
pip install pytest
pytest -q
```

## 判定基準（差分率）

| 差分率 | 判定 |
| --- | --- |
| 0% 〜 1%未満 | OK |
| 1% 〜 5%未満 | Warning |
| 5%以上 | NG |

## ディレクトリ構成

```text
image-alignment-tool/
├─ app.py                  # Streamlit UI（メイン画面 / 結果表示画面）
├─ requirements.txt
├─ src/
│  ├─ image_loader.py      # アップロード・読み込み・前処理
│  ├─ aligner.py           # 自動位置合わせ・手動補正
│  ├─ diff_detector.py     # 重ね合わせ・差分画像生成
│  ├─ report_generator.py  # CSV / Excel / PNG 出力
│  └─ utils.py             # 定数・判定・共通処理
├─ samples/                # デモ用サンプル画像生成
├─ outputs/                # 出力先（任意）
└─ tests/                  # pytest
```

## 設計メモ

- 位置合わせ方式は `src/aligner.py` の `_METHOD_DISPATCH` に登録するだけで追加可能。
- しきい値・判定基準などの設定値は `src/utils.py` に集約。
- 位置合わせ / 差分 / レポートの各処理を関数単位で分割し、UI から独立してテスト可能。
