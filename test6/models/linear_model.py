"""
线性回归模型（明文计算，用于验证加密训练）
"""
import numpy as np
from .model_base import BaseModel

class LinearRegression(BaseModel):
    def __init__(self, n_features):
        self.weights = np.zeros(n_features)

    def predict(self, X):
        return np.dot(X, self.weights)

    def compute_gradients(self, X, y):
        pred = self.predict(X)
        error = pred - y
        gradients = 2 * np.dot(X.T, error) / len(y)   # MSE梯度
        return gradients

    def update(self, gradients, lr):
        self.weights -= lr * gradients