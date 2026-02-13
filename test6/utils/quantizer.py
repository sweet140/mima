"""
量化器：浮点数与整数的相互转换，保持Numpy数组维度
"""
import numpy as np

class Quantizer:
    def __init__(self, scale=100):
        self.scale = scale

    def encode(self, x):
        """浮点 -> 整数（放大）"""
        if isinstance(x, np.ndarray):
            return (x * self.scale).astype(int).tolist()
        if isinstance(x, list):
            return [int(val * self.scale) for val in x]
        return int(x * self.scale)

    def decode(self, x_int, operation_depth=2):
        """
        整数 -> 浮点（缩小）
        operation_depth: 运算深度，用于抵消多次缩放
        """
        return x_int / (self.scale ** operation_depth)