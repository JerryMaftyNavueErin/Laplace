import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import MultivariateNormal, Laplace, MixtureSameFamily, Categorical
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# 超参数配置
dim = 5  # 数据维度
num_samples = 10000  # 样本数量
batch_size = 512  # 批大小
epochs = 1000  # 训练轮数
lr = 1e-3  # 学习率
kl_weight = 0.1  # KL正则化权重


# 生成GMM数据（两个类别，权重各0.5）
def generate_gmm(n_samples):
    mix = Categorical(torch.tensor([0.5, 0.5]))
    comp = MultivariateNormal(
        loc=torch.tensor([[3.0] * dim, [-3.0] * dim]),
        covariance_matrix=torch.stack([torch.eye(dim) * 2, torch.eye(dim) * 2])
    )
    return MixtureSameFamily(mix, comp).sample((n_samples,))


# 生成拉普拉斯数据（独立维度）
def generate_laplace(n_samples):
    return Laplace(0, 1).sample((n_samples, dim))


# 定义转换网络
class TransformationNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, dim)
        )

    def forward(self, x):
        return self.net(x)


# KL散度估计（蒙特卡洛近似）
def compute_kl(gmm_samples, transformed_samples):
    # 计算原始GMM的概率密度
    gmm = MixtureSameFamily(
        Categorical(torch.tensor([0.5, 0.5])),
        MultivariateNormal(torch.tensor([[3.0] * dim, [-3.0] * dim]),
                           torch.stack([torch.eye(dim) * 2, torch.eye(dim) * 2]))
    )
    log_p = gmm.log_prob(gmm_samples)

    # 计算转换后样本的概率密度（假设服从拉普拉斯）
    log_q = Laplace(0, 1).log_prob(transformed_samples).sum(dim=1)

    return (log_p - log_q).mean()


# 训练准备
gmm_data = generate_gmm(num_samples)
laplace_data = generate_laplace(num_samples)

model = TransformationNet()
optimizer = optim.Adam(model.parameters(), lr=lr)
mse_loss = nn.MSELoss()

# 训练循环
loss_history = []
for epoch in range(epochs):
    idx = torch.randperm(num_samples)[:batch_size]
    batch_gmm = gmm_data[idx]
    batch_target = laplace_data[idx]

    transformed = model(batch_gmm)

    # 计算重构损失和KL散度
    recon_loss = mse_loss(transformed, batch_target)
    kl_div = compute_kl(batch_gmm, transformed)

    total_loss = recon_loss + kl_weight * kl_div

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    loss_history.append(total_loss.item())

    if epoch % 100 == 0:
        print(f'Epoch {epoch}: Loss {total_loss.item():.4f} (Recon {recon_loss.item():.4f}, KL {kl_div.item():.4f})')

# 可视化结果
plt.figure(figsize=(15, 5))

# 训练损失曲线
plt.subplot(1, 3, 1)
plt.plot(loss_history)
plt.title('Training Loss')
plt.xlabel('Epoch')

# 使用t-SNE降维可视化分布
tsne = TSNE(n_components=2)
vis_gmm = tsne.fit_transform(gmm_data[:1000].numpy())
vis_laplace = tsne.fit_transform(laplace_data[:1000].numpy())
vis_transformed = tsne.fit_transform(model(gmm_data[:1000]).detach().numpy())

plt.subplot(1, 3, 2)
plt.scatter(vis_gmm[:, 0], vis_gmm[:, 1], alpha=0.5, label='Original GMM')
plt.scatter(vis_laplace[:, 0], vis_laplace[:, 1], alpha=0.5, label='Target Laplace')
plt.title('Original Distributions')
plt.legend()

plt.subplot(1, 3, 3)
plt.scatter(vis_transformed[:, 0], vis_transformed[:, 1], alpha=0.5, c='green', label='Transformed')
plt.scatter(vis_laplace[:, 0], vis_laplace[:, 1], alpha=0.5, label='Target')
plt.title('Transformed vs Target')
plt.legend()

plt.tight_layout()
plt.show()
