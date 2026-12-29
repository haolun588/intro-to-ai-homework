# HW3：社群貼文情緒分類

## 題目

將社群貼文分為 `negative`、`neutral`、`positive` 三類。資料有 9,000 筆標註貼文與 1,000 筆測試貼文，模型限用 `google-bert/bert-base-uncased`。

## 方法

- 自寫 PyTorch 訓練迴圈，單一模型
- 固定 8,100／900 分層切分，重複文字不會同時出現在訓練與驗證集
- 類別加權交叉熵，權重正比於 n^-0.25（n 為該類別的訓練筆數）
- AdamW，學習率 2e-5，3 個 epoch，batch size 2、梯度累積 8 步，最大長度 64，seed 42

## 結果

最終版本：驗證 Macro-F1 約 0.92，Kaggle 約 0.91。

![訓練曲線](assets/curves.png)

各類別驗證 F1 以 neutral 最難：

| negative | neutral | positive |
|---|---|---|
| 約 0.96 | 約 0.86 | 約 0.94 |

實驗比較（皆為約略值）：

| 設定 | 驗證 Macro-F1 | Kaggle |
|---|---|---|
| 未加權 | 0.916 | 0.90 |
| n^-0.5 加權 | 0.926 | 0.90 |
| n^-0.25 加權（最終） | 0.919 | 0.91 |
| FGSM 對抗訓練（第一組） | 0.917 | 0.89 |
| FGSM 對抗訓練（第二組） | 0.909 | 0.90 |
| 分層學習率 | 0.920 | 0.90 |
| URL 正規化 | 0.913 | 0.90 |

最終版本是上表中 Kaggle 分數最高的單一模型，它的驗證分數並不是最高。各設定之間的差距很小，也沒有證明這個排序在其他切分上仍然成立。另外試過五折切分加上 MLM 續訓的三模型集成，Kaggle 約 0.92（略高於最終版本），但沒有作為最終版本。

## 檔案

- `main.py`：指令入口
- `src/`：資料切分、前處理、MLM 續訓、訓練與推論
- `tests/`：單元測試
- `requirements.txt`、`requirements/`：相依套件（`requirements/lock.txt` 為完整版本清單）
- `assets/curves.png`：最終版本的訓練曲線

## 如何執行

以下指令都在本資料夾執行，使用 Python 3.12。

### 安裝

先安裝 CUDA 版 PyTorch，再安裝其他套件：

```bash
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 放置資料

本 repo 未收錄課程資料，請自行放入：

```text
dataset/dataset.csv      標註資料，欄位 id,text,label
dataset/benchmark.csv    測試資料，欄位 id,text
```

### 下載基底模型與產生切分

```bash
python main.py prepare
python main.py eda
```

`prepare` 會把指定版本的 BERT 下載到 `outputs/base_model/` 並核對雜湊；`eda` 會產生固定切分 `outputs/eda/split.json`（需要網路下載 tokenizer）。

### 訓練

```bash
python main.py train --device cuda --seed 42 --epochs 3 --eval-interval 0.5 --batch-size 2 --accumulation-steps 8 --learning-rate 2e-5 --class-weighting quarter-inverse --max-length 64 --preprocessing whitespace-v1 --output-dir outputs/final --checkpoint outputs/final/checkpoint
```

輸出目錄必須是空的或尚不存在。

### 推論

```bash
python main.py predict --device cuda --checkpoint outputs/final/checkpoint --predictions outputs/final/predictions.csv
```

### 測試

測試使用程式內產生的小型假資料，不需要課程資料或 BERT 權重。

```bash
python -m unittest discover -s tests -p "test_*.py"
```
