# preprocess_features.py
"""
特徴量抽出と次元削減スクリプト
timmのEfficientNet-B0を使用して全画像の特徴量を抽出し、UMAPで2次元に削減してCSVに保存する

使い方:
    python preprocess_features.py --data_dir ./dataset --results_dir ./results
"""
import os
import glob
import argparse
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
import umap
import timm


def get_device():
    """デバイスを取得"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: str):
    """ディレクトリが存在しない場合は作成"""
    os.makedirs(path, exist_ok=True)


def gather_image_paths_and_labels(data_dir: str, exclude_list_path: str = None):
    """
    data_dir/train/<class>/*.jpg からパスとラベルを収集する
    除外リスト（irrelevant_images_list.csv）が存在する場合、その画像を除外する
    """
    project_root = os.getcwd()
    exclude_set = set()

    # 除外リストの読み込み
    if exclude_list_path and os.path.exists(exclude_list_path):
        try:
            exclude_df = pd.read_csv(exclude_list_path)
            if 'image_path' in exclude_df.columns:
                exclude_set = set(exclude_df['image_path'].tolist())
                print(f"Loaded {len(exclude_set)} excluded images from {exclude_list_path}")
        except Exception as e:
            print(f"Warning: Failed to load exclude list: {e}")

    train_root = os.path.join(data_dir, "train")
    if not os.path.exists(train_root):
        raise RuntimeError(f"Train directory not found: {train_root}")

    class_dirs = [d for d in os.listdir(train_root) if os.path.isdir(os.path.join(train_root, d))]
    try:
        class_dirs = sorted(class_dirs, key=lambda x: int(x))
    except:
        class_dirs = sorted(class_dirs)

    paths = []
    labels = []
    for cls in class_dirs:
        cls_dir = os.path.join(train_root, cls)
        # 一般的な画像拡張子を拾う
        files = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            files.extend(glob.glob(os.path.join(cls_dir, ext)))

        for f in files:
            # 絶対パスを相対パスに変換して除外リストと比較
            rel_path = os.path.relpath(f, project_root)
            if rel_path not in exclude_set:
                paths.append(f)
                labels.append(int(cls))

    if exclude_set:
        print(f"Filtered out {len(exclude_set)} excluded images. Remaining: {len(paths)} images")

    return paths, labels


class FeatureExtractionDataset(Dataset):
    """特徴量抽出用のDataset"""
    def __init__(self, image_paths, image_size=224):
        self.image_paths = image_paths
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        return img, img_path


def extract_features(model, dataloader, device):
    """全画像の特徴量を抽出"""
    model.eval()
    features = []
    paths = []

    with torch.no_grad():
        for imgs, img_paths in tqdm(dataloader, desc="Extracting features"):
            imgs = imgs.to(device)
            feat = model(imgs)
            features.append(feat.cpu().numpy())
            paths.extend(img_paths)

    features = np.vstack(features)
    return features, paths


def main():
    parser = argparse.ArgumentParser(description="Extract image features and reduce dimensions")
    parser.add_argument("--data_dir", type=str, default="./dataset", help="Dataset directory (train/<class> structure)")
    parser.add_argument("--results_dir", type=str, default="./results", help="Results directory")
    parser.add_argument("--exclude_list", type=str, default=None, help="Path to exclude list CSV (optional)")
    parser.add_argument("--model", type=str, default="efficientnet_b0", help="timm model name (default: efficientnet_b0)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--image_size", type=int, default=224, help="Image size")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers for DataLoader")
    args = parser.parse_args()

    project_root = os.getcwd()
    ensure_dir(args.results_dir)

    # デバイス
    device = get_device()
    print(f"Using device: {device}")

    # 画像パスとラベルの取得
    print("Gathering image paths and labels...")
    paths, labels = gather_image_paths_and_labels(args.data_dir, args.exclude_list)
    print(f"Found {len(paths)} images")

    if len(paths) == 0:
        raise RuntimeError(f"No images found in {args.data_dir}/train")

    # timmモデルのロード（特徴量抽出用）
    print(f"Loading {args.model} model...")
    model = timm.create_model(args.model, pretrained=True, num_classes=0)  # num_classes=0で分類ヘッドを除去
    model = model.to(device)
    model.eval()

    # モデルの出力次元数を確認（デバッグ用）
    with torch.no_grad():
        dummy_input = torch.randn(1, 3, args.image_size, args.image_size).to(device)
        dummy_output = model(dummy_input)
        print(f"Model output dimension: {dummy_output.shape[1]}")

    # DatasetとDataLoaderの作成
    dataset = FeatureExtractionDataset(paths, image_size=args.image_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=True)

    # 特徴量抽出
    print("Extracting features...")
    features, extracted_paths = extract_features(model, dataloader, device)
    print(f"Extracted features shape: {features.shape}")

    # UMAPで次元削減
    print("Reducing dimensions with UMAP...")
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
    coordinates = reducer.fit_transform(features)
    print(f"Reduced coordinates shape: {coordinates.shape}")

    # 相対パスに変換
    relative_paths = [os.path.relpath(path, project_root) for path in extracted_paths]

    # CSVに保存
    df = pd.DataFrame({
        'image_path': relative_paths,
        'label': labels,
        'x': coordinates[:, 0],
        'y': coordinates[:, 1]
    })

    output_path = os.path.join(args.results_dir, "tsne_coordinates.csv")
    df.to_csv(output_path, index=False)
    print(f"Saved coordinates to {output_path}")
    print(f"Total images: {len(df)}")


if __name__ == "__main__":
    main()
