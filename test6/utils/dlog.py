"""
离散对数求解器：Baby-Step Giant-Step 算法，用于从GT群元素恢复整数
"""
from charm.toolbox.pairinggroup import pair

class GTSolver:
    def __init__(self, group, gt_gen, min_val=-1000, max_val=1000, step=100):
        self.group = group
        self.base = gt_gen
        self.min_val = min_val
        self.max_val = max_val
        self.step = step
        self.table = {}

    def safe_exp(self, element, power):
        """支持负指数"""
        power = int(power)
        if power == 0:
            return element ** 0
        elif power > 0:
            return element ** power
        else:
            pos_pow = element ** abs(power)
            return pos_pow ** -1

    def precompute(self):
        """预计算baby step表"""
        print("⚡ 正在为GT群预计算离散对数表...")
        curr = self.safe_exp(self.base, self.min_val)
        giant_step = self.safe_exp(self.base, self.step)

        num_steps = (self.max_val - self.min_val) // self.step + 2
        for i in range(num_steps):
            key = self.group.serialize(curr)
            val = self.min_val + i * self.step
            self.table[key] = val
            curr *= giant_step
        print(f"✅ 预计算完成，表大小: {len(self.table)}")

    def solve(self, target):
        """求解离散对数：target = base^x 返回 x"""
        curr = target
        for j in range(self.step):
            key = self.group.serialize(curr)
            if key in self.table:
                giant_val = self.table[key]
                return giant_val - j
            curr *= self.base
        return None