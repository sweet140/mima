"""
数据集划分工具
"""
from sklearn.model_selection import train_test_split

def split_data(X0, X1, y, test_size=0.2, random_state=42):
    """
    纵向联邦学习的数据划分：同时划分X0、X1、y，保持样本对应
    """
    X0_train, X0_test, X1_train, X1_test, y_train, y_test = train_test_split(
        X0, X1, y, test_size=test_size, random_state=random_state
    )
    return (X0_train, X1_train, y_train), (X0_test, X1_test, y_test)