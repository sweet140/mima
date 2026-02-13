"""
基础配置：训练超参数、路径等
"""
import os

# 数据路径（可配置）
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'diabetes.csv')

# 训练参数
SCALE = 8               # 量化精度
LR = 0.8              # 学习率
EPOCHS = 50             # 训练轮数
BATCH_SIZE = 16         # 批次大小
TEST_SIZE = 0.2         # 测试集比例
RANDOM_STATE = 42       # 随机种子