# HW1：帕魯分群

## 題目

把 287 隻 Palworld 帕魯依屬性分成 9 群。每隻帕魯有 60 維特徵（顏色與 CLIP 影像特徵，由課程提供且已標準化）。

## 方法

- 只用 NumPy 實作 K-Means
- k-means++ 初始化
- 重啟 20 次，取 inertia 最小的結果（seed 0）

課程分成 Silhouette 與 ARI 兩個部分評分，兩部分使用同一份分群結果。

## 結果

Silhouette 約 0.069（課程基準 0.06）。

## 檔案

- `kmeans.py`：K-Means 實作與分群主程式
- `requirements.txt`：相依套件

## 如何執行

將課程提供的 `features.npy` 放在本資料夾（本 repo 未收錄），然後執行：

```bash
pip install -r requirements.txt
python kmeans.py
```

分群結果會寫到本資料夾的 `labels.csv`（欄位 `id,label`）。
