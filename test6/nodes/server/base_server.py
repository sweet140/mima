"""
服务器基类
"""
from abc import ABC, abstractmethod

class BaseServer(ABC):
    @abstractmethod
    def setup_crypto(self):
        pass

    @abstractmethod
    def aggregate(self, gradients):
        pass