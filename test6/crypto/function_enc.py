"""
二次函数加密方案：qMIFE (Quadratic Multi-Input Functional Encryption)
基于双线性配对，实现带随机化的语义安全加密及TTP辅助解密。
"""
from charm.toolbox.pairinggroup import PairingGroup, ZR, G1, G2, GT, pair
import numpy as np

class FullQMIFE:
    """完整的qMIFE方案，包含随机化加密及TTP去噪解密"""
    def __init__(self, curve='MNT159'):
        self.group = PairingGroup(curve)

    def setup(self):
        """生成公私钥：g1, g2, h1, h2, gt 以及私钥 s1, s2"""
        g1 = self.group.random(G1)
        g2 = self.group.random(G2)

        s1 = self.group.random(ZR)
        s2 = self.group.random(ZR)

        h1 = g1 ** s1
        h2 = g2 ** s2
        gt = pair(g1, g2)

        pk = {'g1': g1, 'g2': g2, 'h1': h1, 'h2': h2, 'gt': gt}
        msk = {'s1': s1, 's2': s2}
        return pk, msk

    def safe_exp(self, element, power):
        """支持负整数次幂的群元素幂运算"""
        power = int(power)
        if power == 0:
            return element ** 0
        elif power > 0:
            return element ** power
        else:
            pos_pow = element ** abs(power)
            return pos_pow ** -1

    def encrypt_vector(self, pk, vector_x):
        """
        随机化加密向量 x:
        L: { 'val': g1^x * h1^r1, 'noise': g1^r1 }
        R: { 'val': g2^x * h2^r2, 'noise': g2^r2 }
        """
        L = []
        R = []
        g1, h1 = pk['g1'], pk['h1']
        g2, h2 = pk['g2'], pk['h2']

        for val in vector_x:
            r1 = self.group.random(ZR)
            r2 = self.group.random(ZR)

            l_val_x = self.safe_exp(g1, val)
            l_val_noise = h1 ** r1
            L.append({
                'val': l_val_x * l_val_noise,
                'noise': g1 ** r1
            })

            r_val_x = self.safe_exp(g2, val)
            r_val_noise = h2 ** r2
            R.append({
                'val': r_val_x * r_val_noise,
                'noise': g2 ** r2
            })

        return {'L': L, 'R': R}

    def keygen(self, msk, function_instructions):
        """生成功能密钥（直接返回指令集，简化实现）"""
        return function_instructions

    def decrypt_with_msk(self, pk, msk, functional_key, all_ciphertexts):
        """
        TTP辅助解密：利用私钥 s1, s2 去除噪声，然后执行配对
        """
        final_element = pk['gt'] ** 0
        s1, s2 = msk['s1'], msk['s2']

        for inst in functional_key:
            try:
                ct_L = all_ciphertexts[inst['left_client']]['L'][inst['left_feat']]
                ct_R = all_ciphertexts[inst['right_client']]['R'][inst['right_feat']]
                coeff = inst['coeff']

                # 去噪
                pure_L = ct_L['val'] / (ct_L['noise'] ** s1)
                pure_R = ct_R['val'] / (ct_R['noise'] ** s2)

                # 配对
                pairing_res = pair(pure_L, pure_R)
                term = self.safe_exp(pairing_res, coeff)
                final_element *= term
            except (IndexError, KeyError):
                continue
        return final_element


class FunctionalVectorGenerator:
    """
    对应论文Algorithm 2 & 3: 构建功能向量指令c和子向量subc
    用于生成计算梯度各分量所需的配对指令。
    """
    def __init__(self, S, N):
        self.S = S      # Batch size (每个样本的特征数？此处S=1)
        self.N = N      # 普通客户端数量（不包括标签方）

    def subcgen(self, w_j, j):
        """
        Algorithm 3: 构建子向量系数映射 (sample_idx, feature_idx) -> coeff
        """
        coeffs = {}
        if j < self.N and w_j is not None:
            # 普通客户端：系数来自权重w_j
            for s in range(self.S):
                for f in range(len(w_j)):
                    coeffs[(s, f)] = w_j[f]
        elif j == self.N:
            # 标签方：系数为1
            for s in range(self.S):
                coeffs[(s, 0)] = 1.0
        return coeffs

    def cgen(self, w_dict, target_client_i, target_feature_p):
        """
        Algorithm 2: 生成计算梯度分量(i,p)所需的功能指令列表
        每条指令包含左客户端、左特征、右客户端、右特征、样本索引、系数
        """
        instructions = []
        for n in range(self.N + 1):
            w_n = w_dict.get(n)
            d_coeffs = self.subcgen(w_n, n)
            for (s, f), val in d_coeffs.items():
                instruction = {
                    "left_client": n,
                    "left_feat": f,
                    "right_client": target_client_i,
                    "right_feat": target_feature_p,
                    "sample_idx": s,
                    "coeff": val
                }
                instructions.append(instruction)
        return instructions