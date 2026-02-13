"""
密文运算辅助函数
"""
from charm.toolbox.pairinggroup import ZR

def safe_exp(element, power):
    """
    支持负指数的幂运算（直接调用FullQMIFE中的同名方法）
    这里提供独立函数，便于其他模块调用
    """
    power = int(power)
    if power == 0:
        return element ** 0
    elif power > 0:
        return element ** power
    else:
        return (element ** abs(power)) ** -1