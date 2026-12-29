"""以中央差分檢查各層與損失函數的反向傳播。執行：python -m unittest"""
import unittest

import numpy as np

from layers import Bias, MatMul, ReLU, Sequential, Sigmoid, Softmax
from losses import BinaryCrossEntropy, CrossEntropy, MeanSquaredError

STEP = 1e-6


def numerical_grad(f, x):
    """純量函數 f() 對陣列 x 的中央差分梯度（原地擾動 x 後還原）。"""
    grad = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        original = x[index]
        x[index] = original + STEP
        plus = f()
        x[index] = original - STEP
        minus = f()
        x[index] = original
        grad[index] = (plus - minus) / (2 * STEP)
    return grad


class GradientTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def assert_close(self, analytic, numeric):
        self.assertEqual(analytic.shape, numeric.shape)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7)

    def check_layer(self, layer, x):
        """以 L = sum(layer(x) * weight) 檢查輸入梯度與參數梯度。"""
        weight = self.rng.standard_normal(layer.forward(x).shape)

        def loss():
            return np.sum(layer.forward(x) * weight)

        loss()
        input_grad = layer.backward(weight)
        param_grads = [g.copy() for g in layer.grads()]
        self.assert_close(input_grad, numerical_grad(loss, x))
        self.assertEqual(len(param_grads), len(layer.params()))
        for param, grad in zip(layer.params(), param_grads):
            self.assert_close(grad, numerical_grad(loss, param))

    def check_loss(self, loss_fn, y_pred, y_true):
        """以 L = sum(每筆損失 * weight) 檢查對預測值的梯度。"""
        weight = self.rng.standard_normal(y_pred.shape[0])

        def loss():
            return np.sum(loss_fn.forward(y_pred, y_true) * weight)

        loss()
        self.assert_close(loss_fn.backward(weight), numerical_grad(loss, y_pred))

    def test_matmul(self):
        self.check_layer(MatMul(self.rng.standard_normal((4, 3))), self.rng.standard_normal((5, 4)))

    def test_bias(self):
        self.check_layer(Bias(self.rng.standard_normal(4)), self.rng.standard_normal((5, 4)))

    def test_relu(self):
        # 避開不可微分的 0 附近
        x = self.rng.uniform(0.1, 2.0, (5, 4)) * self.rng.choice([-1.0, 1.0], (5, 4))
        self.check_layer(ReLU(), x)

    def test_sigmoid(self):
        self.check_layer(Sigmoid(), self.rng.standard_normal((5, 4)))

    def test_softmax(self):
        self.check_layer(Softmax(), self.rng.standard_normal((5, 4)))

    def test_mean_squared_error(self):
        y_pred = self.rng.standard_normal((5, 4))
        y_true = self.rng.standard_normal((5, 4))
        self.check_loss(MeanSquaredError(), y_pred, y_true)

    def test_cross_entropy(self):
        y_pred = self.rng.uniform(0.1, 0.9, (5, 4))
        y_pred /= y_pred.sum(axis=1, keepdims=True)
        self.check_loss(CrossEntropy(), y_pred, self.rng.integers(0, 4, 5))

    def test_binary_cross_entropy(self):
        y_pred = self.rng.uniform(0.1, 0.9, (5, 1))
        y_true = self.rng.integers(0, 2, (5, 1)).astype(float)
        self.check_loss(BinaryCrossEntropy(), y_pred, y_true)

    def test_sequential_network(self):
        network = Sequential(
            MatMul(self.rng.standard_normal((4, 6))), Bias(self.rng.standard_normal(6)), ReLU(),
            MatMul(self.rng.standard_normal((6, 3))), Bias(self.rng.standard_normal(3)), Softmax(),
        )
        loss_fn = CrossEntropy()
        x = self.rng.standard_normal((5, 4))
        y_true = self.rng.integers(0, 3, 5)
        weight = np.full(5, 1 / 5)

        def loss():
            return np.sum(loss_fn.forward(network.forward(x), y_true) * weight)

        loss()
        input_grad = network.backward(loss_fn.backward(weight))
        param_grads = [g.copy() for g in network.grads()]
        self.assert_close(input_grad, numerical_grad(loss, x))
        self.assertEqual(len(param_grads), 4)
        for param, grad in zip(network.params(), param_grads):
            self.assert_close(grad, numerical_grad(loss, param))


if __name__ == "__main__":
    unittest.main()
