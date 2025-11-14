# Interactive Image Cleansing Tool

画像データセットからノイズ画像を視覚的に選択・除外するためのインタラクティブツールです。

## 機能

- **特徴量抽出**: timmライブラリのモデル（デフォルト: EfficientNet-B0）を使用して画像の特徴量を抽出
- **次元削減**: UMAPを使用して2次元空間に可視化
- **インタラクティブ選択**: PlotlyとDashを使用したWebベースのUI
- **画像プレビュー**: ホバーで画像をプレビュー
- **除外リスト管理**: 選択した画像をCSVファイルに保存

## 必要な環境

- Python 3.7以上
- CUDA対応GPU（推奨、CPUでも動作可能）

## インストール

```bash
pip install -r requirements.txt
```

## 入力ファイル形式

### 1. データセット構造

ツールは以下のディレクトリ構造を期待します：

```
dataset/
  train/
    0/          # クラス0の画像
      image1.jpg
      image2.jpg
      ...
    1/          # クラス1の画像
      image1.jpg
      ...
    2/          # クラス2の画像
      ...
```

**要件**:
- `dataset/train/<class>/` の構造であること
- `<class>` は数値（0, 1, 2...）または文字列
- 対応画像形式: `.jpg`, `.jpeg`, `.png`, `.bmp`
- 画像パスはプロジェクトルートからの相対パスで保存されます

### 2. 除外リストCSV（オプション）

`preprocess_features.py`で使用する除外リストの形式：

```csv
image_path
dataset/train/0/image1.jpg
dataset/train/1/image2.jpg
```

**要件**:
- 必須列: `image_path`
- パスはプロジェクトルートからの相対パス
- `preprocess_features.py`の`--exclude_list`オプションで指定

### 3. 特徴量座標CSV（interactive_cleansing.ipynb用）

`interactive_cleansing.ipynb`が読み込むCSVファイルの形式：

```csv
image_path,label,x,y
dataset/train/0/image1.jpg,0,0.123,-0.456
dataset/train/1/image2.jpg,1,0.789,0.234
```

**要件**:
- 必須列: `image_path`, `label`, `x`, `y`
- `image_path`: プロジェクトルートからの相対パス
- `label`: クラスラベル（数値）
- `x`, `y`: UMAPで削減された2D座標（浮動小数点数）
- `preprocess_features.py`の実行で自動生成されます

## 使い方

### 1. データセットの準備

上記の「入力ファイル形式」に従ってデータセットを準備してください。

### 2. 特徴量抽出と次元削減

```bash
python preprocess_features.py --data_dir ./dataset --results_dir ./results
```

**入力**:
- `--data_dir`: データセットディレクトリ（`train/<class>/`構造）
- `--exclude_list`: 除外リストCSVファイルのパス（オプション）

**出力**:
- `results/tsne_coordinates.csv`: 画像パス、ラベル、2D座標を含むCSVファイル

**オプション**:
- `--data_dir`: データセットディレクトリ（デフォルト: `./dataset`）
- `--results_dir`: 結果保存ディレクトリ（デフォルト: `./results`）
- `--exclude_list`: 除外リストCSVファイルのパス（オプション）
- `--model`: timmモデル名（デフォルト: `efficientnet_b0`）
- `--batch_size`: バッチサイズ（デフォルト: 32）
- `--image_size`: 画像サイズ（デフォルト: 224）
- `--num_workers`: DataLoaderのワーカー数（デフォルト: 4）

**他の特徴量抽出モデルを使用する場合**:

`--model`オプションでtimmライブラリがサポートする任意のモデルを指定できます：

```bash
# ResNet-50を使用
python preprocess_features.py --data_dir ./dataset --results_dir ./results --model resnet50

# Vision Transformer (ViT)を使用
python preprocess_features.py --data_dir ./dataset --results_dir ./results --model vit_base_patch16_224

# ConvNeXtを使用
python preprocess_features.py --data_dir ./dataset --results_dir ./results --model convnext_tiny

# MobileNet-V3を使用（軽量モデル）
python preprocess_features.py --data_dir ./dataset --results_dir ./results --model mobilenetv3_large_100
```

**利用可能なモデル一覧**:
```bash
python -c "import timm; print(timm.list_models())"
```

**注意事項**:
- モデルによって出力される特徴量の次元数が異なります（例: EfficientNet-B0は1280次元、ResNet-50は2048次元）
- より大きなモデルは処理時間が長くなりますが、より高品質な特徴量が得られる可能性があります
- 軽量モデル（MobileNet、EfficientNet-Liteなど）は処理が高速ですが、特徴量の品質はやや劣る場合があります
- モデルによって推奨される`--image_size`が異なる場合があります（例: ViTは通常224、一部のモデルは384）

### 3. インタラクティブクレンジング

**前提条件**: `preprocess_features.py`を実行して`results/tsne_coordinates.csv`を生成しておく必要があります。

Jupyter Notebookを起動して、`interactive_cleansing.ipynb`を開きます：

```bash
jupyter notebook interactive_cleansing.ipynb
```

または、JupyterLabを使用：

```bash
jupyter lab interactive_cleansing.ipynb
```

**入力ファイル**:
- `results/tsne_coordinates.csv`: 特徴量座標CSV（必須）
- `irrelevant_images_list.csv`: 既存の除外リスト（オプション、存在する場合自動読み込み）

**使い方**:
1. セルを順番に実行します
2. 最後のセルでDashアプリが起動します
3. ブラウザで表示されたURLにアクセスします
4. 散布図上で点にホバーすると画像がプレビューされます
5. ラッソツール（上部ツールバー）で除外したい画像を選択します
6. "Save Selected Images"ボタンをクリックして除外リストに追加します

**出力ファイル**:
- `irrelevant_images_list.csv`: 除外する画像のパスリスト（自動生成・更新）

### 4. 除外リストの使用

除外リストは`irrelevant_images_list.csv`に保存されます。このファイルは以下の形式です：

```csv
image_path
dataset/train/0/image1.jpg
dataset/train/1/image2.jpg
...
```

このファイルを`preprocess_features.py`の`--exclude_list`オプションで指定することで、次回の特徴量抽出時に除外されます。

## ファイル構成

```
cassava_image_cleansing_tool/
├── preprocess_features.py      # 特徴量抽出スクリプト
├── interactive_cleansing.ipynb  # インタラクティブクレンジングツール
├── requirements.txt             # 依存パッケージ
├── README.md                    # このファイル
└── .gitignore                  # Git除外設定
```

## 出力ファイル

- `results/tsne_coordinates.csv`: 画像パス、ラベル、2D座標を含むCSVファイル
- `irrelevant_images_list.csv`: 除外する画像のパスリスト

## 注意事項

- 大量の画像を処理する場合、特徴量抽出に時間がかかります
- GPUを使用すると処理が大幅に高速化されます
- 除外リストは相対パスで保存されます（プロジェクトルート基準）
- **異なるモデルで抽出した特徴量は互換性がありません**。同じモデルを使用してください
- モデルを変更した場合は、`results/tsne_coordinates.csv`を再生成する必要があります
