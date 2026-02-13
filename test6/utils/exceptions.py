"""
自定义异常
"""

class CryptoError(Exception):
    """加密相关错误"""
    pass

class DLogError(Exception):
    """离散对数求解错误"""
    pass