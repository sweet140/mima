"""
聚合服务器：负责初始化加密系统、生成功能密钥、计算密文梯度、更新全局模型
"""
import numpy as np
from crypto.function_enc import FullQMIFE, FunctionalVectorGenerator
from utils.dlog import GTSolver
from utils.quantizer import Quantizer
from nodes.server.base_server import BaseServer

class AggregateServer(BaseServer):
    def __init__(self, n_clients=2, n_features=10, n_label_client=2):
        # 调用父类初始化（抽象基类必须调用super().__init__）
        super().__init__()
        
        self.n_clients = n_clients          # 普通客户端数量
        self.n_label_client = n_label_client # 标签方客户端ID
        self.n_features = n_features        # 总特征数
        self.qmife = FullQMIFE()
        self.pk = None
        self.msk = None
        self.solver = None
        self.quantizer = None
        self.algo_gen = None
        self.weights = None  # 初始化为None，在setup_crypto中赋值

    def setup_crypto(self, curve='MNT159', dlog_range=100000, dlog_step=500, scale=8):
        """初始化加密系统、DLog预计算、量化器"""
        self.qmife = FullQMIFE(curve)
        self.pk, self.msk = self.qmife.setup()
        self.solver = GTSolver(self.qmife.group, self.pk['gt'],
                               min_val=-dlog_range, max_val=dlog_range, step=dlog_step)
        self.solver.precompute()
        self.quantizer = Quantizer(scale=scale)
        self.algo_gen = FunctionalVectorGenerator(S=1, N=self.n_clients)
        self.weights = np.zeros(self.n_features)  # 初始化权重

    def generate_instructions(self, weights_int, target_client, target_feature):
        """生成功能密钥指令"""
        # 拆分权重
        n_feat_client0 = 5   # 可根据实际配置
        n_feat_client1 = self.n_features - n_feat_client0
        w0_part = [-val for val in weights_int[:n_feat_client0]]
        w1_part = [-val for val in weights_int[n_feat_client0:]]
        weights_dict = {
            0: w0_part,
            1: w1_part,
            self.n_label_client: [1]   # 标签方系数
        }
        return self.algo_gen.cgen(weights_dict, target_client, target_feature)

    def compute_batch_gradient(self, batch_ciphertexts, instructions):
        """对一批样本的密文进行聚合，返回解密后的梯度值（整数）"""
        enc_sum = self.pk['gt'] ** 0
        for cts in batch_ciphertexts:
            enc_sum *= self.qmife.decrypt_with_msk(self.pk, self.msk, instructions, cts)
        grad_int = self.solver.solve(enc_sum)
        return grad_int if grad_int is not None else 0

    def update_weights(self, gradients, lr):
        """更新全局权重"""
        if self.weights is None:
            raise RuntimeError("请先调用 setup_crypto 初始化权重！")
        self.weights += lr * gradients

    # ========== 核心补充：实现抽象方法 aggregate ==========
    def aggregate(self, client_updates):
        """
        联邦学习核心聚合逻辑（抽象方法必须实现）
        :param client_updates: 客户端上传的更新数据，格式为列表：
                               [(client_id, ciphertexts), ...]
        :return: 聚合后的梯度（用于更新全局权重）
        """
        # 1. 检查前置条件
        if self.pk is None or self.msk is None:
            raise RuntimeError("请先调用 setup_crypto 初始化加密系统！")
        if not client_updates:
            raise ValueError("没有客户端更新数据可聚合！")

        # 2. 初始化梯度存储
        gradients = np.zeros(self.n_features)

        # 3. 遍历每个特征维度计算梯度
        for feat_idx in range(self.n_features):
            # 3.1 量化当前权重（转为整数）
            weights_int = self.quantizer.quantize(self.weights)
            
            # 3.2 生成当前特征的功能密钥指令
            # 目标客户端：按特征归属分配（示例：前5个特征归client0，后5个归client1）
            target_client = 0 if feat_idx < 5 else 1
            instructions = self.generate_instructions(weights_int, target_client, feat_idx)
            
            # 3.3 收集所有客户端的密文
            batch_ciphertexts = [cts for _, cts in client_updates]
            
            # 3.4 计算该特征的聚合梯度（整数）
            grad_int = self.compute_batch_gradient(batch_ciphertexts, instructions)
            
            # 3.5 反量化梯度（转回浮点数）
            grad_float = self.quantizer.dequantize(grad_int)
            
            # 3.6 存入梯度数组
            gradients[feat_idx] = grad_float

        # 4. 返回聚合后的梯度
        return gradients