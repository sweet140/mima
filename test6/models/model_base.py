"""
模型基类
"""
from abc import ABC, abstractmethod

class BaseModel(ABC):
    @abstractmethod
    def predict(self, X):
        pass

    @abstractmethod
    def compute_gradients(self, X, y):
        pass

    @abstractmethod
    def update(self, gradients, lr):
        pass