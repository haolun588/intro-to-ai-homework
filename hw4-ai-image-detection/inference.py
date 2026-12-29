"""HW4 推論：讀 checkpoint，對 dataset/submission/<id>.png 產生 id,label。
只做前向推論（model.eval + no_grad），不更新任何參數或 BN 統計。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from train import DetectorNet, forward_prob, normalize_batch, val_transform

ROOT = os.path.dirname(os.path.abspath(__file__))


class SubmissionDataset(Dataset):
    def __init__(self, ids, img_dir, preproc="crop"):
        self.ids, self.img_dir, self.preproc = ids, img_dir, preproc

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(os.path.join(self.img_dir, self.ids[i] + ".png")) as im:
            return val_transform(im, preproc=self.preproc), i


def predict_prob(model, x, device, tta="none", patch_size=0):
    """x 為已正規化的 batch；回傳 sigmoid 機率。hflip：原圖與水平翻轉（dims=[3]）的機率平均。
    patch_size>0：每次前向改為小塊網格機率平均（見 train.forward_prob）；hflip 時對翻轉圖同樣做小塊平均。"""
    p = forward_prob(model, x, patch_size)
    if tta == "hflip":
        p = (p + forward_prob(model, torch.flip(x, dims=[3]), patch_size)) / 2
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join("saved_models", "best_model.pth"))
    ap.add_argument("--output", default="submission_labels.csv")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--tta", choices=["none", "hflip"], default="none",
                    help="none：單次前向（預設）；hflip：原圖與水平翻轉的 sigmoid 機率取平均（僅推論時，不更新任何參數）")
    args = ap.parse_args()

    ckpt_path = args.checkpoint if os.path.isabs(args.checkpoint) else os.path.join(ROOT, args.checkpoint)
    out_path = args.output if os.path.isabs(args.output) else os.path.join(ROOT, args.output)
    probs_path = os.path.splitext(out_path)[0] + "_probs.csv"
    for p in (out_path, probs_path):
        if os.path.exists(p):
            sys.exit(f"錯誤：{p} 已存在，不覆寫。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    input_mode = ckpt.get("config", {}).get("input_mode", "rgb")
    gauss_sigma = ckpt.get("config", {}).get("gauss_sigma", 1.0)
    mean, std = ckpt["norm"]["mean"], ckpt["norm"]["std"]
    model = DetectorNet(input_mode=input_mode, gauss_sigma=gauss_sigma, norm_std=std).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    preproc = ckpt.get("config", {}).get("preproc", "crop")
    print(f"preproc={preproc}")
    patch_size = int(ckpt.get("config", {}).get("patch_size", 0) or 0)
    print(f"input_mode={input_mode} gauss_sigma={gauss_sigma}")
    print(f"patch_size={patch_size}")
    print(f"tta={args.tta}")

    ids = pd.read_csv(os.path.join(ROOT, "dataset", "submission_labels.csv"), dtype={"id": str})["id"].tolist()
    dl = DataLoader(SubmissionDataset(ids, os.path.join(ROOT, "dataset", "submission"), preproc), batch_size=args.batch_size,
                    shuffle=False, num_workers=args.num_workers)
    probs = np.zeros(len(ids), dtype=np.float64)
    with torch.no_grad():
        for x, idx in dl:
            x = normalize_batch(x.to(device), mean, std)
            probs[idx.numpy()] = predict_prob(model, x, device, args.tta, patch_size).cpu().numpy()

    labels = (probs >= 0.5).astype(int)
    pd.DataFrame({"id": ids, "label": labels}).to_csv(out_path, index=False)
    pd.DataFrame({"id": ids, "label": labels, "prob": probs}).to_csv(probs_path, index=False)
    print(f"已輸出 {out_path}（{len(ids)} 列）與 {probs_path}；label=1 比例 {labels.mean():.4f}")


if __name__ == "__main__":
    main()
