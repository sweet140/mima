"""
训练客户端：持有本地数据，执行加密，并提供密文
"""
import numpy as np
from crypto.function_enc import FullQMIFE
from utils.quantizer import Quantizer
from .base_client import BaseClient

class TrainClient(BaseClient):
    def __init__(self, client_id, data, quantizer):
        # 仅新增：调用父类初始化（抽象基类必须执行，无其他改动）
        super().__init__()
        
        self.client_id = client_id
        self.data = data          # 原始特征数据 (n_samples, n_features)
        self.quantizer = quantizer
        self.encrypted_data = []  # 加密后的密文列表
        self.n_samples = data.shape[0]

    # 仅新增：实现抽象方法 load_data（极简适配，不影响你的原有逻辑）
    def load_data(self):
        """实现BaseClient要求的抽象方法（仅占位，保持原有逻辑）"""
        # 你的数据已经在__init__中传入，这里无需额外操作
        return self.data

    def encrypt_data(self, pk, qmife):
        """使用给定的公钥和加密实例加密所有样本"""
        self.encrypted_data = []
        for row in self.quantizer.encode(self.data):
            ct = qmife.encrypt_vector(pk, row)
            self.encrypted_data.append(ct)
        return self.encrypted_data

    def get_ciphertexts(self, indices):
        """返回指定样本索引的密文列表"""
        return [self.encrypted_data[i] for i in indices]