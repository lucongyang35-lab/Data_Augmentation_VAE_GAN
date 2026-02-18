"""
模块2：VAE模型
包含：物理机理增强的VAE
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, Dict
from .shared_components import PhysicsKnowledgeLayer, build_shared_decoder


class ProcessDataset(Dataset):
    """工艺数据集类"""

    def __init__(self, data, normalize: bool = True):
        from sklearn.preprocessing import StandardScaler

        self.data = data.copy()
        self.input_cols = ["AP_time", "TDL_time", "rpm", "temperature",
                           "max_torque", "volume_fraction", "AP_volume_fraction", "R"]
        self.output_cols = ["AP_viscosity", "TDL_viscosity"]

        # 提取数据
        self.X = self.data[self.input_cols].values.astype(np.float32)
        self.y = self.data[self.output_cols].values.astype(np.float32)

        # 归一化
        self.normalize = normalize
        if normalize:
            self.X_scaler = StandardScaler()
            self.y_scaler = StandardScaler()
            self.X = self.X_scaler.fit_transform(self.X)
            self.y = self.y_scaler.fit_transform(self.y)

        # 转换为张量
        self.X_tensor = torch.from_numpy(self.X)
        self.y_tensor = torch.from_numpy(self.y)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.X_tensor[idx], self.y_tensor[idx]

    def denormalize(self, X_norm, y_norm):
        """反归一化"""
        if self.normalize:
            X_orig = self.X_scaler.inverse_transform(X_norm)
            y_orig = self.y_scaler.inverse_transform(y_norm)
            return X_orig, y_orig
        return X_norm, y_norm


class PhysicsInformedVAE(nn.Module):
    """物理机理增强的变分自编码器"""

    def __init__(self, input_dim: int = 8, output_dim: int = 2,
                 latent_dim: int = 16, device: str = "cpu"):
        super().__init__()
        self.device = device
        self.latent_dim = latent_dim
        self.output_dim = output_dim

        # ========= Encoder =========
        # 输入：工艺参数 x + 粘度 y
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + output_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2)
        )

        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)

        # ========= Physics =========
        self.physics_layer = PhysicsKnowledgeLayer(input_dim)
        physics_feature_dim = 21

        # ========= Shared Decoder =========
        self.decoder = build_shared_decoder(
            latent_dim=latent_dim,
            physics_feature_dim=physics_feature_dim,
            output_dim=output_dim
        )

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """编码为潜变量的均值和方差"""
        combined = torch.cat([x, y], dim=1)
        h = self.encoder(combined)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """重参数化技巧"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """从潜变量解码"""
        # 注入物理知识
        physics_features = self.physics_layer(x)

        # 结合潜变量和物理特征
        combined = torch.cat([z, physics_features], dim=1)

        # 解码（归一化到0-1）
        y_normalized = self.decoder(combined)

        # 反归一化到实际范围
        y = self.denormalize_viscosity(y_normalized)

        return y

    def denormalize_viscosity(self, normalized: torch.Tensor) -> torch.Tensor:
        """将归一化的粘度反归一化到实际范围"""
        ap_min, ap_max = 5.0, 200.0
        tdl_min, tdl_max = 0.5, 80.0

        denormalized = torch.zeros_like(normalized)
        denormalized[:, 0] = ap_min + normalized[:, 0] * (ap_max - ap_min)
        denormalized[:, 1] = tdl_min + normalized[:, 1] * (tdl_max - tdl_min)

        return denormalized

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播"""
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        y_recon = self.decode(z, x)
        return y_recon, mu, logvar

    def generate(self, x: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        """生成新数据"""
        batch_size = x.shape[0]

        # 从先验分布采样
        z = torch.randn(batch_size * n_samples, self.latent_dim, device=self.device)

        # 扩展输入参数
        x_expanded = x.repeat(n_samples, 1)

        # 解码
        y_generated = self.decode(z, x_expanded)

        # 如果n_samples > 1，重新调整形状
        if n_samples > 1:
            y_generated = y_generated.view(batch_size, n_samples, self.output_dim)

        return y_generated

    def pretrain(self, dataloader, epochs: int = 200, lr: float = 1e-3,
                 kl_weight: float = 1e-3, device: str = "cpu"):
        """预训练VAE"""
        from .shared_components import PhysicsConstraintLoss

        self.to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        physics_criterion = PhysicsConstraintLoss()

        print("\n[Stage 1] VAE pretraining started")

        for epoch in range(epochs):
            self.train()
            total_loss = 0.0

            for batch_X, batch_y in dataloader:
                x = batch_X.to(device)
                y = batch_y.to(device)

                y_hat, mu, logvar = self(x, y)

                recon_loss = F.mse_loss(y_hat, y)
                kl_loss = -0.5 * torch.mean(
                    1 + logvar - mu.pow(2) - logvar.exp()
                )
                physics_loss = physics_criterion(x, y_hat)

                loss = recon_loss + kl_weight * kl_loss + 0.05 * physics_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            if epoch % 50 == 0 or epoch == epochs - 1:
                print(f"[VAE] Epoch {epoch:4d} | Loss = {total_loss:.4f}")

        print("[Stage 1] VAE pretraining finished\n")
        return self