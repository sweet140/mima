"""
数据加载器：提供糖尿病数据集、模拟数据等
"""
import numpy as np
from sklearn.datasets import load_diabetes, make_regression
from sklearn.preprocessing import StandardScaler

class SimpleDataLoader:  
    """简单的模拟数据加载器（仅用于快速测试）"""
    def load_data(self):
        print("📊 正在生成模拟数据 (Samples=10, Features=2)...")
        X, y = make_regression(n_samples=10, n_features=2, noise=0.1, random_state=42)
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        X0 = X[:, [0]]
        X1 = X[:, [1]]
        return X0, X1, y

class DiabetesDataLoader:
    """真实糖尿病数据集加载器，并进行纵向切分"""
    def __init__(self):
        self.scaler_y = None

    def load_data(self):
        print("📊 [Data] 正在加载真实数据集: Diabetes (糖尿病进展预测)...")
        diabetes = load_diabetes()
        X, y = diabetes.data, diabetes.target

        # 标准化
        scaler_x = StandardScaler()
        X = scaler_x.fit_transform(X)

        # 对y进行标准化，并保存scaler供后续使用
        self.scaler_y = StandardScaler()
        y = self.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

        # 纵向切分：Client0 前5个特征，Client1 后5个特征
        mid_point = 5
        X0 = X[:, :mid_point]
        X1 = X[:, mid_point:]

        return X0, X1, y

    def inverse_transform_y(self, y_scaled):
        """将标准化的y还原为原始尺度"""
        if self.scaler_y:
            return self.scaler_y.inverse_transform(y_scaled.reshape(-1, 1)).flatten()
        return y_scaled