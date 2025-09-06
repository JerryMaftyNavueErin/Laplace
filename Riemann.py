import numpy as np
from math import pi


def riemann_integral(n, a=5, h=0.5):
    """
    用黎曼和逼近 R^n 上的积分 ∫ e^{-||x||²/2} dx
    :param n: 维度 (1-10)
    :param a: 截断区域 [-a, a]^n
    :param h: 每个维度的步长
    :return: 积分近似值
    """
    # 生成每个维度的坐标点
    x = [np.arange(-a, a, h) for _ in range(n)]

    # 生成n维网格
    grid = np.meshgrid(*x)

    # 计算每个点的范数平方 ||x||^2
    norm_sq = np.sum(np.square(grid), axis=0)

    # 计算函数值 e^{-||x||^2/2}
    func_values = np.exp(-norm_sq / 2)

    # 计算积分近似值（体积乘以函数值之和）
    volume = (h ** n)  # 每个小立方体的体积
    integral = np.sum(func_values) * volume

    return integral


# 理论值 (2π)^{n/2}
def theoretical_value(n):
    return (2 * pi) ** (n / 2)


# 测试1-4维（更高维请谨慎调整步长h）
for n in range(1, 7):
    approx = riemann_integral(n, a=5, h=0.5)
    theory = theoretical_value(n)
    error = abs(approx - theory) / theory * 100
    print(f"维度 {n}: 近似值={approx:.4f}, 理论值={theory:.4f}, 相对误差={error:.2f}%")
