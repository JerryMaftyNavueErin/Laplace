import torch
import torch.distributions as dist
from torch.optim import Adam
import numpy as np

# 生成模拟数据
np.random.seed(42)
K = 5  # 混合成分数
dim = 7  # 数据维度
N = 1000  # 数据点数量

# 真实权重
w_true = np.random.dirichlet(np.ones(K))
print("真实权重:", w_true)

# 生成各成分的均值和协方差（假设已知）
mu_np = [np.random.randn(dim) for _ in range(K)]
covs_np = [np.eye(dim) for _ in range(K)]  # 协方差矩阵设为对角阵

# 生成数据
z_np = np.random.choice(K, size=N, p=w_true)
X_np = np.array([np.random.multivariate_normal(mu_np[k], covs_np[k]) for k in z_np])

# 转换为PyTorch张量
X = torch.tensor(X_np, dtype=torch.float32)
mu = [torch.tensor(m, dtype=torch.float32) for m in mu_np]
covs = [torch.tensor(c, dtype=torch.float32) for c in covs_np]

# 预先计算每个数据点的各成分对数概率
log_N = torch.zeros(N, K)
for i in range(N):
    for k in range(K):
        mvn = dist.MultivariateNormal(mu[k], covariance_matrix=covs[k])
        log_N[i, k] = mvn.log_prob(X[i])

# 变分参数初始化
alpha = torch.nn.Parameter(torch.ones(K, dtype=torch.float32))
optimizer = Adam([alpha], lr=0.05)

# 训练参数
num_samples = 20  # 每次迭代的样本数
num_epochs = 800

# 训练循环
for epoch in range(num_epochs):
    optimizer.zero_grad()

    # 通过Gamma分布重参数化采样Dirichlet
    concentration = alpha
    rate = torch.ones_like(concentration)
    gamma_dist = dist.Gamma(concentration, rate)
    y = gamma_dist.rsample((num_samples,))  # 采样Gamma变量
    w_samples = y / y.sum(dim=1, keepdim=True)  # 归一化得到Dirichlet样本

    # 计算变分分布的对数概率
    log_q = dist.Dirichlet(alpha).log_prob(w_samples)

    # 先验对数概率（均匀Dirichlet）
    log_prior = dist.Dirichlet(torch.ones(K)).log_prob(w_samples)

    # 计算对数似然
    logw_samples = torch.log(w_samples)  # S x K
    log_terms = logw_samples.unsqueeze(1) + log_N.unsqueeze(0)  # SxNxK
    log_sums = torch.logsumexp(log_terms, dim=2)  # SxN
    log_likelihood = log_sums.sum(dim=1)  # S

    # 计算ELBO并反向传播
    elbo = (log_prior + log_likelihood - log_q).mean()
    (-elbo).backward()  # 最大化ELBO等价于最小化负ELBO
    optimizer.step()

    if epoch % 100 == 0:
        with torch.no_grad():
            alpha_norm = alpha / alpha.sum()
            print(f"Epoch {epoch}, ELBO: {elbo.item():.2f}, 当前估计权重: {alpha_norm.numpy().round(3)}")

# 输出最终估计权重
w_est = (alpha / alpha.sum()).detach().numpy()
print("\n推断结果:")
print("真实权重:", w_true.round(3))
print("估计权重:", w_est.round(3))
