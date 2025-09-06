import numpy as np

# 参数设置
num_dims = 10  # 维度范围1到10
num_paths = 10000  # 轨道数量
T = 0.1  # 模拟时间
dt = 0.01  # 时间步长
N_steps = int(T / dt)  # 时间步数
x0_initial = 1.0  # 初始点分量值

# 预计算初始密度和正则化常数
initial_log_density = np.zeros(num_dims)
normalization_const = np.zeros(num_dims)  # 新增：正则化常数

for n in range(1, num_dims + 1):
    # 标准正态密度公式： (2π)^(-n/2) * exp(-||x0||²/2)
    log_norm = -0.5 * n * np.log(2 * np.pi)  # 正则化常数的对数
    normalization_const[n - 1] = np.exp(log_norm)  # 正则化常数
    initial_log_density[n - 1] = log_norm - 0.5 * n * x0_initial ** 2

result = np.zeros(num_dims)  # 原计算结果
density_ratio = np.zeros(num_dims)  # 密度比值

for n in range(1, num_dims + 1):
    # --- 初始密度计算 ---
    log_initial = initial_log_density[n - 1]

    # --- 蒙特卡洛模拟部分 ---
    x0 = np.ones(n) * x0_initial
    log_density_sum = 0.0

    # 模拟num_paths条轨道
    for _ in range(num_paths):
        x = x0.copy()
        # 正向迭代
        for _ in range(N_steps):
            drift = 0.5*x * dt
            diffusion = np.sqrt(2)*np.random.randn(n)
            x += drift + diffusion

        # 计算终点的密度（对数空间）
        sum_sq = np.sum(x ** 2)
        log_density = -0.5 * n * np.log(2 * np.pi) - 0.5 * sum_sq
        log_density_sum += log_density

    # --- 结果处理 ---
    log_avg_density = log_density_sum / num_paths - np.log(num_paths)
    avg_density = np.exp(log_avg_density)

    # 计算最终结果（原需求）
    result[n - 1] = avg_density * np.exp(n * T)

    # 计算密度比值（新增需求）
    density_ratio[n - 1] = np.exp(log_initial - np.log(avg_density))

# 输出结果
print("维度 | 正则化常数 (2π)^{-n/2} | 初始密度 (理论值) | 模拟结果 × e^{nT} | 密度比值 (初始/模拟)")
for n in range(num_dims):
    print(
        f"n={n + 1:2d} | {1/normalization_const[n]:.3e} | {np.exp(initial_log_density[n]):.3e} | {result[n]:.3e} | {density_ratio[n]:.4f}"
    )


