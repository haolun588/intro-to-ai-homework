# HW2：反向傳播

## 題目

不使用自動微分，實作神經網路常見層與損失函數的前向與反向傳播。

## 方法

只用 NumPy。層包括矩陣乘法、偏置、ReLU、Sigmoid、Softmax，以及串接用的 `Sequential`；損失函數包括均方誤差、交叉熵與二元交叉熵。

## 結果

以課程的檢查程式（未收錄）與 PyTorch 比對梯度：

| 網路 | 層寬 | 梯度誤差 |
|---|---|---|
| 多分類 | 784-256-128-10 | 約 2e-7 |
| 二元分類 | 100-64-32-1 | 約 8e-8 |

## 檔案

- `layers.py`：各種層
- `losses.py`：損失函數
- `test_gradients.py`：用中央差分檢查反向傳播的測試

## 如何執行

不需要任何資料。

```bash
pip install -r requirements.txt
python -m unittest
```
