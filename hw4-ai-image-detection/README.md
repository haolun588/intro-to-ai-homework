# HW4：AI 生成圖片偵測

## 題目

判斷一張圖片是真實（0）還是 AI 生成（1）。

## 方法

- 模型：自寫的小型 ResNet（約 280 萬參數），隨機初始化
- 輸入：高斯殘差 `x - GaussianBlur(x, σ=0.5)`，影像短邊先縮放到 224
- 訓練：每次隨機取 64×64 小塊
- 推論：用覆蓋全圖的 16 個小塊，取機率平均

聲明：模型從隨機初始化訓練，未使用任何預訓練權重；只使用官方 train 資料，無額外資料集。

## 結果

Kaggle 準確率約 0.84。改進過程：

| 版本 | Kaggle 準確率 |
|---|---|
| RGB baseline | 約 0.79 |
| NPR 殘差 | 約 0.82 |
| 高斯殘差 | 約 0.82–0.84（隨 seed 變動） |
| 高斯殘差＋小塊訓練 | 約 0.84 |

- 整張圖版本的驗證準確率約 0.99，遠高於 Kaggle。這表示測試集的分布與訓練資料不同，驗證分數不能代表測試表現；推測原因是測試集含有未見過的生成器或影像退化。
- 加入退化增強反而使 Kaggle 分數下降（約 0.71–0.81）。

## 檔案

- `train.py`：模型、資料處理與訓練
- `inference.py`：推論
- `requirements.txt`：相依套件

## 如何執行

需要支援 CUDA 的 GPU。以下指令都在本資料夾執行。

### 安裝

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

### 放置資料

本 repo 未收錄課程資料與模型權重，請自行放入：

```text
dataset/train/                  訓練影像
dataset/train_labels.csv        訓練標籤（欄位 id,label,degradation）
dataset/submission/             測試影像 <id>.png（只做推論）
dataset/submission_labels.csv   測試 id 清單
```

### 訓練

```bash
python train.py --run-id final --seed 42 --preproc resize --input-mode gauss --gauss-sigma 0.5 --patch-size 64
```

- 結果寫到 `outputs/final/`；目錄已存在時會停止，請換一個 `--run-id`。
- 切分檔 `splits/split_seed42_val15.csv` 不存在時，會以 seed 42、驗證比例 15% 自動產生。
- 訓練不是完全確定性的，重跑結果可能略有差異。

### 推論

把 `outputs/final/best.pth` 複製為 `saved_models/best_model.pth`，然後執行：

```bash
python inference.py --output predictions_labels.csv
```

輸出 `id,label`，並另外寫出對應的機率檔。輸出檔已存在時會停止。

## 參考資料

- NPR 殘差輸入概念：Tan et al., "Rethinking the Up-Sampling Operations in CNN-based Generative Network for Generalizable Deepfake Detection", CVPR 2024。依概念自行實作（`train.py` 的 `DetectorNet(input_mode="npr")`），未使用原作者程式碼或權重。
- 高斯殘差輸入（`x - GaussianBlur(x)`）依「gaussian residual」概念自行實作，未使用他人程式碼或權重。
- `--patch-size` 小塊訓練依「local feature」概念自行實作，推論對覆蓋全圖的小塊網格機率平均（不更新參數）。
- ResNet 殘差塊概念參考 He et al., "Deep Residual Learning for Image Recognition", CVPR 2016，網路為自行實作。
