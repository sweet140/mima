"""
客户端基类
"""
from abc import ABC, abstractmethod

class BaseClient(ABC):
    @abstractmethod
    def load_data(self):
        pass

    @abstractmethod
    def encrypt_data(self, pk):
        pass

    @abstractmethod
    def get_ciphertexts(self, indices):
        pass