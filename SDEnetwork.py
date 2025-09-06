import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


# 定义神经网络模型
class SDEApproximator(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),  # 输入: 时间t + n维状态x
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim)  # 输出: 下一状态Δx
        )

    def forward(self, t, x):
        inp = torch.cat([t, x], dim=1)  # 拼接时间和状态
        return self.net(inp)


# 训练函数
def train_sde_network(n, mu, sigma, num_steps=5000, dt=0.01, batch_size=64, hidden_dim=32):
    model = SDEApproximator(n, hidden_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for step in range(num_steps):
        optimizer.zero_grad()

        # 生成随机初始状态和时间
        x_t = torch.randn(batch_size, n)  # X_t ~ N(0, 1)
        t = torch.rand(batch_size, 1) * 5  # 时间均匀采样于[0,5]
        dW = torch.randn(batch_size, n) * np.sqrt(dt)  # 布朗运动增量

        # 神经网络预测下一状态
        x_next_pred = model(t, x_t)

        # 计算SDE动态真值
        mu_val = mu(t, x_t)  # 漂移项 μ(t, X_t)
        sigma_val = sigma(t, x_t)  # 扩散项 σ(t, X_t)
        x_next_true = x_t + mu_val * dt + sigma_val * dW

        # L²损失函数
        loss = torch.mean((x_next_pred - x_next_true) ** 2)
        loss.backward()
        optimizer.step()

        if step % 500 == 0:
            print(f"Step {step}, Loss: {loss.item():.4f}")

    return model


# 示例：几何布朗运动（用户自定义漂移项和扩散项）
n = 3  # 维度


def mu(t, x):
    return 0.1 * x  # 漂移项 μ(t,x) = 0.1x


def sigma(t, x):
    return 0.2 * x  # 扩散项 σ(t,x) = 0.2x


# 训练模型
model = train_sde_network(n, mu, sigma, num_steps=5000, hidden_dim=64)

# 测试：生成预测路径
with torch.no_grad():
    x0 = torch.ones(1, n)  # 初始状态X0 = [1,1,1]
    timesteps = torch.linspace(0, 5, 100).unsqueeze(1)
    path = [x0]
    for t in timesteps[1:]:
        dt = t - timesteps[timesteps < t][-1] if t > 0 else 0.01
        dW = torch.randn(1, n) * np.sqrt(dt)
        x_next = model(t.unsqueeze(0), path[-1])
        path.append(x_next)

    print("预测路径末状态:", path[-1])
