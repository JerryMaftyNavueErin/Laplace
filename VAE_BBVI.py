import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

# 参数设置
input_dim = 2
latent_dim = 2
n_components = 4  # GMM成分数
n_samples = 2000
epochs = 300
batch_size = 128
lr = 1e-3


# 生成复杂GMM数据
def generate_gmm_data():
    # 定义4个高斯分布的参数
    means = np.array([[3, 3], [-3, 3], [-3, -3], [3, -3]])  # 四角分布
    covariances = np.array([  # 不同方向的协方差矩阵
        [[0.8, 0], [0, 1.2]],
        [[1.0, 0.6], [0.6, 0.8]],
        [[0.5, -0.4], [-0.4, 0.7]],
        [[1.2, 0], [0, 0.5]]
    ])
    weights = np.array([0.25, 0.3, 0.2, 0.25])  # 各成分权重

    # 使用sklearn的GMM生成更复杂分布
    gmm = GaussianMixture(n_components=n_components,
                          covariance_type='full',
                          random_state=42)
    gmm.means_init = means
    gmm.weights_ = weights
    gmm.means_ = means
    gmm.covariances_ = covariances
    gmm.precisions_cholesky_ = np.linalg.cholesky(np.linalg.inv(covariances))

    X, _ = gmm.sample(n_samples)
    return torch.FloatTensor(X)


X = generate_gmm_data()

# 可视化原始数据
plt.figure(figsize=(8, 4))
plt.subplot(121)
plt.scatter(X[:, 0], X[:, 1], c='b', s=1, alpha=0.5)
plt.title("GMM Data Distribution")


# VAE模型（保持原结构）
class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 2 * latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim)
        )

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu, log_var = torch.chunk(h, 2, dim=1)
        z = self.reparameterize(mu, log_var)
        x_recon = self.decoder(z)
        return x_recon, mu, log_var


# 训练流程（保持原样）
model = VAE()
optimizer = optim.Adam(model.parameters(), lr=lr)

loss_history = []
for epoch in range(epochs):
    permutation = torch.randperm(X.size(0))
    for i in range(0, X.size(0), batch_size):
        batch_idx = permutation[i:i + batch_size]
        x_batch = X[batch_idx]

        x_recon, mu, log_var = model(x_batch)

        recon_loss = 0.5 * torch.sum((x_recon - x_batch) ** 2)
        kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        loss = recon_loss + kl_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    loss_history.append(loss.item())
    if (epoch + 1) % 50 == 0:
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}')

# 可视化训练损失
plt.subplot(122)
plt.plot(loss_history)
plt.title("Training Loss")
plt.tight_layout()
plt.show()

# 结果可视化（新增潜在空间成分分析）
with torch.no_grad():
    # 编码潜在空间
    h = model.encoder(X)
    mu, log_var = torch.chunk(h, 2, dim=1)
    z = model.reparameterize(mu, log_var).numpy()

    # 生成新样本
    z_samples = torch.randn(500, latent_dim)
    x_gen = model.decoder(z_samples).numpy()

    # 重构样本
    x_recon = model(X).numpy()

# 综合可视化
plt.figure(figsize=(15, 5))

# 潜在空间分布
plt.subplot(131)
plt.scatter(z[:, 0], z[:, 1], c='r', s=1, alpha=0.5)
plt.title("Latent Space")

# 重构数据对比
plt.subplot(132)
plt.scatter(X[:, 0], X[:, 1], c='gray', s=1, alpha=0.2, label="Original")
plt.scatter(x_recon[:, 0], x_recon[:, 1], c='b', s=1, alpha=0.5, label="Reconstructed")
plt.title("Reconstruction Comparison")
plt.legend()

# 生成数据对比
plt.subplot(133)
plt.scatter(X[:, 0], X[:, 1], c='gray', s=1, alpha=0.2, label="Original")
plt.scatter(x_gen[:, 0], x_gen[:, 1], c='g', s=1, alpha=0.5, label="Generated")
plt.title("Generation Comparison")
plt.legend()

plt.tight_layout()
plt.show()
