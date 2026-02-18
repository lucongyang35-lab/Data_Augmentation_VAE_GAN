"""
模块2：GAN模型
包含：物理机理增强的GAN生成器和判别器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, Tuple
from .shared_components import PhysicsKnowledgeLayer, PhysicsRuleChecker, PhysicsConstraintLoss
from .vae_models import ProcessDataset
from torch.utils.data import DataLoader
class PhysicsConstraintDiscriminator(nn.Module):
    """物理约束增强的判别器"""

    def __init__(self, input_dim: int = 8, output_dim: int = 2):
        super().__init__()

        # 主判别网络
        self.main_discriminator = nn.Sequential(
            nn.Linear(input_dim + output_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(32, 16),
            nn.LeakyReLU(0.2),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

        # 物理规则检查器
        self.physics_checker = PhysicsRuleChecker()

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x_params: torch.Tensor, y_viscosity: torch.Tensor) -> torch.Tensor:
        """
        判别输入是否为真实数据

        参数:
            x_params: 输入参数 [batch_size, input_dim]
            y_viscosity: 粘度数据 [batch_size, output_dim]

        返回:
            判别结果 [batch_size, 1]
        """
        # 合并参数和粘度
        combined = torch.cat([x_params, y_viscosity], dim=1)

        # 基础判别分数
        base_score = self.main_discriminator(combined)

        # 物理规则检查
        physics_score = self.physics_checker(x_params, y_viscosity)

        # 综合得分
        final_score = 0.7 * base_score + 0.3 * physics_score

        return final_score


class PhysicsInformedGenerator(nn.Module):
    """物理机理增强的 GAN 生成器（VAE Decoder 初始化版）"""

    def __init__(self, input_dim: int = 8, output_dim: int = 2,
                 latent_dim: int = 16, device: str = "cpu", vae_decoder: nn.Module = None):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.latent_dim = latent_dim
        self.device = device

        # ---------- 物理知识层 ----------
        self.physics_layer = PhysicsKnowledgeLayer(input_dim)
        self.physics_feature_dim = 21  # PhysicsKnowledgeLayer 输出维度

        # ---------- GAN latent 投影层（x + z → latent） ----------
        self.latent_projector = nn.Sequential(
            nn.Linear(input_dim + latent_dim, latent_dim),
            nn.LeakyReLU(0.2)
        )

        # ---------- Decoder（优先使用 VAE Decoder） ----------
        if vae_decoder is not None:
            print("PhysicsInformedGenerator: 使用 VAE Decoder 初始化 GAN Generator")
            self.decoder = vae_decoder
            self.use_vae_decoder = True
        else:
            self.use_vae_decoder = False
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim + self.physics_feature_dim, 64),
                nn.BatchNorm1d(64),
                nn.LeakyReLU(0.2),
                nn.Linear(64, 32),
                nn.BatchNorm1d(32),
                nn.LeakyReLU(0.2),
                nn.Linear(32, output_dim),
                nn.Sigmoid()
            )

        # ---------- 工艺类型预测器（辅助任务） ----------
        self.process_predictor = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 9),
            nn.Softmax(dim=1)
        )

        # ---------- 权重初始化 ----------
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重（避免覆盖 VAE Decoder）"""
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if self.use_vae_decoder and "decoder" in name:
                    continue  # 不覆盖 VAE decoder 权重
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        """
        前向传播
        """
        batch_size = x.size(0)

        # 1️⃣ GAN 随机噪声
        z = torch.randn(batch_size, self.latent_dim, device=x.device)

        # 2️⃣ 物理知识特征
        physics_features = self.physics_layer(x)  # [B, 21]

        # 3️⃣ 构造 GAN latent
        latent_input = torch.cat([x, z], dim=1)  # [B, input_dim + latent_dim]
        latent = self.latent_projector(latent_input)  # [B, latent_dim]

        # 4️⃣ 工艺类型预测（辅助任务）
        process_probs = self.process_predictor(latent)

        # 5️⃣ latent + physics → decoder
        decoder_input = torch.cat([latent, physics_features], dim=1)  # [B, latent+physics]
        viscosity_norm = self.decoder(decoder_input)

        # 6️⃣ 反归一化
        viscosity = self.denormalize_viscosity(viscosity_norm)

        return viscosity, process_probs

    def denormalize_viscosity(self, normalized: torch.Tensor) -> torch.Tensor:
        """将归一化粘度反归一化到物理范围"""
        ap_min, ap_max = 5.0, 200.0
        tdl_min, tdl_max = 0.5, 80.0

        out = torch.zeros_like(normalized)
        out[:, 0] = ap_min + normalized[:, 0] * (ap_max - ap_min)
        out[:, 1] = tdl_min + normalized[:, 1] * (tdl_max - tdl_min)

        return out

    def generate(self, x: torch.Tensor) -> torch.Tensor:
        """仅生成粘度（不返回工艺类型）"""
        viscosity, _ = self.forward(x)
        return viscosity


class PhysicsInformedGANTrainer:
    """物理机理增强的GAN训练器"""

    def __init__( self,input_dim: int = 8,output_dim: int = 2,
                latent_dim: int = 16,
                device: str = "cpu",
                vae_decoder: nn.Module = None,
                freeze_decoder_epochs: int = 50):

        self.device = torch.device(device)
        self.freeze_decoder_epochs = freeze_decoder_epochs
        # ===== Generator =====
        self.generator = PhysicsInformedGenerator(
            input_dim, output_dim, latent_dim, device
        ).to(self.device)

        # 👉 用 VAE decoder 初始化 GAN generator
        if vae_decoder is not None:
            print("使用 VAE Decoder 初始化 GAN Generator")
            self.generator.decoder.load_state_dict(
                vae_decoder.state_dict()
            )
            self.generator.use_vae_decoder = True
        else:
            print("使用随机初始化 GAN Generator")
            self.generator.use_vae_decoder = False

        # ===== Discriminator（⚠️ 必须无条件创建）=====
        self.discriminator = PhysicsConstraintDiscriminator(
            input_dim, output_dim
        ).to(self.device)

        # ===== Optimizers =====
        self.g_optimizer = optim.Adam(
            self.generator.parameters(), lr=0.0002, betas=(0.5, 0.999)
        )
        self.d_optimizer = optim.Adam(
            self.discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999)
        )

        self.criterion = nn.BCELoss()
        self.physics_criterion = PhysicsConstraintLoss()

        # ===== 安全兜底 =====
        assert hasattr(self, "discriminator"), \
            "discriminator 未初始化，GANTrainer 结构错误"

        # 训练历史
        self.history = {
            'd_loss': [],
            'g_loss': [],
            'physics_loss': []
        }

    def ap_peak_correlation_loss(self, X, y):
        """
        强制 AP_volume_fraction 与 AP_viscosity 正相关
        """
        ap = X[:, 6]  # AP_volume_fraction
        peak = y[:, 0]  # AP_viscosity

        ap = ap - ap.mean()
        peak = peak - peak.mean()

        corr = torch.sum(ap * peak) / (
                torch.sqrt(torch.sum(ap ** 2)) *
                torch.sqrt(torch.sum(peak ** 2)) + 1e-6
        )

        return 1.0 - corr

    def train_step(self, real_X: torch.Tensor, real_y: torch.Tensor) -> Dict[str, float]:
        """单步训练"""
        real_X = real_X.to(self.device)
        real_y = real_y.to(self.device)

        batch_size = real_X.shape[0]

        # 准备标签
        real_labels = torch.ones(batch_size, 1, device=self.device) * 0.9  # 标签平滑
        fake_labels = torch.zeros(batch_size, 1, device=self.device)

        # ========== 训练判别器 ==========
        self.d_optimizer.zero_grad()

        # 真实数据的损失
        real_output = self.discriminator(real_X, real_y)
        d_loss_real = self.criterion(real_output, real_labels)

        # 生成假数据
        fake_y, _ = self.generator(real_X)
        fake_output = self.discriminator(real_X, fake_y.detach())
        d_loss_fake = self.criterion(fake_output, fake_labels)

        # 判别器总损失
        d_loss = d_loss_real + d_loss_fake
        d_loss.backward()
        self.d_optimizer.step()


        # ========== 训练生成器 =========
        self.g_optimizer.zero_grad()

        fake_y, process_probs = self.generator(real_X)
        fake_output = self.discriminator(real_X, fake_y)

        g_loss_adversarial = self.criterion(fake_output, real_labels)
        physics_loss = self.physics_criterion(real_X, fake_y)
        corr_loss = self.ap_peak_correlation_loss(real_X, fake_y)

        g_loss = (
                g_loss_adversarial
                + 0.1 * physics_loss
                + 0.5 * corr_loss  # ⭐ 强相关
        )

        g_loss.backward()
        self.g_optimizer.step()

        # 记录损失
        self.history['d_loss'].append(d_loss.item())
        self.history['g_loss'].append(g_loss.item())
        self.history['physics_loss'].append(physics_loss.item())

        return {
            'd_loss': d_loss.item(),
            'g_loss': g_loss.item(),
            'physics_loss': physics_loss.item()
        }

    def train(self, dataset: ProcessDataset, epochs: int = 1000,
              batch_size: int = 32, print_interval: int = 100):
        """训练GAN"""
        # 确保batch_size不超过数据集大小
        batch_size = min(batch_size, len(dataset))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        print(f"开始训练GAN，共{epochs}个epoch，批量大小{batch_size}")
        print("-" * 60)

        for epoch in range(epochs):
            # ========= 这里：冻结 / 解冻 VAE Decoder =========
            if self.generator.use_vae_decoder:
                if epoch < self.freeze_decoder_epochs:
                    for p in self.generator.decoder.parameters():
                        p.requires_grad = False
                else:
                    for p in self.generator.decoder.parameters():
                        p.requires_grad = True
            # ===============================================
            epoch_d_loss = 0
            epoch_g_loss = 0
            epoch_physics_loss = 0
            n_batches = 0

            for batch_X, batch_y in dataloader:
                losses = self.train_step(batch_X, batch_y)
                epoch_d_loss += losses['d_loss']
                epoch_g_loss += losses['g_loss']
                epoch_physics_loss += losses['physics_loss']
                n_batches += 1

            # 打印进度
            if (epoch + 1) % print_interval == 0 or epoch == 0:
                avg_d_loss = epoch_d_loss / max(n_batches, 1)
                avg_g_loss = epoch_g_loss / max(n_batches, 1)
                avg_physics_loss = epoch_physics_loss / max(n_batches, 1)

                print(f"Epoch [{epoch + 1}/{epochs}] "
                      f"D_loss: {avg_d_loss:.4f} "
                      f"G_loss: {avg_g_loss:.4f} "
                      f"Physics_loss: {avg_physics_loss:.4f}")

                # 生成示例验证
                if epoch == 0 or (epoch + 1) % (print_interval * 2) == 0:
                    self._validate_generation(dataset, n_samples=3)

        print("GAN训练完成!")

    def _validate_generation(self, dataset: ProcessDataset, n_samples: int = 3):
        """验证生成质量"""
        self.generator.eval()

        with torch.no_grad():
            # 获取一些真实数据
            indices = np.random.choice(len(dataset), min(n_samples, len(dataset)), replace=False)
            real_X = torch.stack([dataset[i][0] for i in indices])
            real_y = torch.stack([dataset[i][1] for i in indices])

            real_X = real_X.to(self.device)

            # 生成假数据
            fake_y, process_probs = self.generator(real_X)

            # 反归一化
            if dataset.normalize:
                real_X_np, real_y_np = dataset.denormalize(
                    real_X.cpu().numpy(), real_y.cpu().numpy()
                )
                _, fake_y_np = dataset.denormalize(
                    real_X.cpu().numpy(), fake_y.cpu().numpy()
                )
            else:
                real_X_np = real_X.cpu().numpy()
                real_y_np = real_y.cpu().numpy()
                fake_y_np = fake_y.cpu().numpy()

            # 打印对比
            print("\n生成验证（前3个样本）:")
            print("真实粘度 vs 生成粘度")
            for i in range(min(3, n_samples)):
                print(f"样本{i + 1}: 真实AP={real_y_np[i, 0]:.1f}, TDL={real_y_np[i, 1]:.1f} | "
                      f"生成AP={fake_y_np[i, 0]:.1f}, TDL={fake_y_np[i, 1]:.1f}")

        self.generator.train()

    def save_models(self, path: str):
        """保存模型"""
        torch.save({
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'g_optimizer_state_dict': self.g_optimizer.state_dict(),
            'd_optimizer_state_dict': self.d_optimizer.state_dict(),
            'history': self.history
        }, path)
        print(f"模型已保存到: {path}")

    def load_models(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
        self.d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
        self.history = checkpoint['history']
        print(f"模型已从 {path} 加载")