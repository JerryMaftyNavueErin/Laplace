import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf, logsumexp
# 设置全局字体参数（解决中文显示问题）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用系统内置中文字体（例如黑体）
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示异常
# 参数设置
a = 5  # 均匀分布的截断区间 [-a, a]
dims = np.arange(1, 31)  # 维度范围：1到30
N = 100000  # 每个维度的采样数量

# 存储相对误差
errors = []

for d in dims:
    # 生成均匀分布样本：在 [-a, a]^d 中采样
    samples = np.random.uniform(low=-a, high=a, size=(N, d))

    # 计算目标分布的对数密度（标准正态分布）
    target_log = -0.5 * np.sum(samples ** 2, axis=1) - 0.5 * d * np.log(2 * np.pi)

    # 计算建议分布的对数密度（均匀分布）
    proposal_log = -d * np.log(2 * a)  # 均匀分布密度为 (1/(2a))^d

    # 计算对数权重（避免数值下溢）
    log_weights = target_log - proposal_log

    # 估计积分值（使用logsumexp稳定计算）
    log_estimate = logsumexp(log_weights) - np.log(N)
    integral_estimate = np.exp(log_estimate)

    # 计算真实积分值：erf(a/sqrt(2))^d
    integral_true = erf(a / np.sqrt(2)) ** d

    # 计算相对误差
    relative_error = np.abs(integral_estimate - integral_true) / integral_true
    errors.append(relative_error)
    print(
        f"维度 {d:2d}: 真实值 = {integral_true:.6f}, 估计值 = {integral_estimate:.6f}, 相对误差 = {relative_error:.6f}")

# 绘制结果
plt.figure(figsize=(10, 6))
plt.plot(dims, errors, marker='o', linestyle='-', color='darkorange')
plt.yscale('log')  # 对数坐标显示
plt.xlabel("维度", fontsize=12)
plt.ylabel("相对误差（对数尺度）", fontsize=12)
plt.title(f"重要性采样相对误差（a={a}）", fontsize=14)
plt.grid(True, which="both", linestyle='--', alpha=0.5)
plt.show()

