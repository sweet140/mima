"""
主训练流程：初始化系统、加载数据、加密、训练、评估
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from tqdm import tqdm

import sys
import os

# 将项目根目录添加到 Python 路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import base_config as cfg
from config import crypto_config as crypto_cfg
from data.data_loader import DiabetesDataLoader
from data.data_splitter import split_data
from crypto.function_enc import FullQMIFE, FunctionalVectorGenerator
from utils.quantizer import Quantizer
from utils.dlog import GTSolver
from nodes.server.aggregate_server import AggregateServer
from nodes.clients.train_client import TrainClient

def main():
    print("\n🚀 启动纵向联邦学习训练 (qMIFE + VFL)")
    print("=" * 60)

    # 1. 初始化服务器（聚合方）
    server = AggregateServer(n_clients=2, n_features=10, n_label_client=2)
    server.setup_crypto(curve=crypto_cfg.CURVE,
                        dlog_range=crypto_cfg.DLOG_RANGE,
                        dlog_step=crypto_cfg.DLOG_STEP,
                        scale=cfg.SCALE)

    # 2. 加载数据
    loader = DiabetesDataLoader()
    X0, X1, y = loader.load_data()
    (X0_train, X1_train, y_train), (X0_test, X1_test, y_test) = split_data(
        X0, X1, y, test_size=cfg.TEST_SIZE, random_state=cfg.RANDOM_STATE
    )
    n_train = len(y_train)

    # 3. 创建客户端并加密数据
    print("\n[Phase 2] 正在加密数据...")
    client0 = TrainClient(0, X0_train, server.quantizer)
    client1 = TrainClient(1, X1_train, server.quantizer)

    # 标签方也作为一个特殊客户端
    label_client = TrainClient(2, y_train.reshape(-1, 1), server.quantizer)

    enc_X0 = client0.encrypt_data(server.pk, server.qmife)
    enc_X1 = client1.encrypt_data(server.pk, server.qmife)
    enc_Y = label_client.encrypt_data(server.pk, server.qmife)

    # 为了方便，将所有客户端的密文存储在一个列表中
    all_ciphertexts = []  # 实际上训练时按批次取用，此处仅示意
    for i in range(n_train):
        all_ciphertexts.append([enc_X0[i], enc_X1[i], enc_Y[i]])

    # 4. 训练循环
    print("\n[Phase 3] 开始梯度下降训练...")
    history = {'train_loss': [], 'test_loss': [], 'test_r2': []}

    for epoch in range(cfg.EPOCHS):
        indices = np.arange(n_train)
        np.random.shuffle(indices)
        train_loss_accum = 0
        overflow_count = 0

        with tqdm(total=n_train, desc=f"   Epoch {epoch+1}/{cfg.EPOCHS}", unit="sample") as pbar:
            for start in range(0, n_train, cfg.BATCH_SIZE):
                batch_idx = indices[start:min(start+cfg.BATCH_SIZE, n_train)]
                current_bs = len(batch_idx)

                # 获取当前batch的密文
                batch_cts = [all_ciphertexts[i] for i in batch_idx]

                # 量化当前权重
                w_int = server.quantizer.encode(server.weights)

                # 计算10个特征维度的梯度
                batch_grads = []
                for feat_idx in range(10):
                    t_client = 0 if feat_idx < 5 else 1
                    t_p = feat_idx if feat_idx < 5 else feat_idx - 5

                    instructions = server.generate_instructions(w_int, t_client, t_p)
                    grad_int = server.compute_batch_gradient(batch_cts, instructions)

                    if grad_int == 0:
                        overflow_count += 1

                    grad_float = server.quantizer.decode(grad_int, operation_depth=3) / current_bs
                    batch_grads.append(grad_float)

                # 更新权重
                grads = np.array(batch_grads)
                grads = np.clip(grads, -5.0, 5.0)   # 梯度裁剪
                server.update_weights(grads, cfg.LR)

                # 明文计算loss（监控）
                batch_X = np.hstack([X0_train[batch_idx], X1_train[batch_idx]])
                batch_y = y_train[batch_idx]
                pred = np.dot(batch_X, server.weights)
                loss = np.mean((batch_y - pred) ** 2)
                train_loss_accum += loss * current_bs

                pbar.update(current_bs)
                pbar.set_postfix({"Loss": f"{loss:.4f}", "Ovf": overflow_count})

        # Epoch结束评估
        avg_train_loss = train_loss_accum / n_train
        X_test_full = np.hstack([X0_test, X1_test])
        y_pred = np.dot(X_test_full, server.weights)
        test_loss = np.mean((y_test - y_pred) ** 2)
        r2 = r2_score(y_test, y_pred)

        history['train_loss'].append(avg_train_loss)
        history['test_loss'].append(test_loss)
        history['test_r2'].append(r2)

    # 5. 结果可视化
    print("\n✅ 训练完成！")
    print(f"最终 Test Loss: {history['test_loss'][-1]:.4f}")
    print(f"最终 Test R2:   {history['test_r2'][-1]:.4f}")

    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, cfg.EPOCHS+1), history['train_loss'], 'b-o', label='Train Loss')
    plt.plot(range(1, cfg.EPOCHS+1), history['test_loss'], 'r--s', label='Test Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epoch'); plt.ylabel('MSE Loss'); plt.grid(True); plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(range(1, cfg.EPOCHS+1), history['test_r2'], 'g-^', label='Test R2')
    plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    plt.title('R2 Score')
    plt.xlabel('Epoch'); plt.grid(True); plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()