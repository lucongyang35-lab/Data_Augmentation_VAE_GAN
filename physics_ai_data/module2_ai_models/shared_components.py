"""
模块2：共享组件
包含：物理知识层、物理规则检查器、物理约束损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple


class PhysicsKnowledgeLayer(nn.Module):
    """物理知识注入层"""

    def __init__(self, input_dim: int = 8, feature_dim: int = 16):
        super().__init__()

        # 温度影响模型
        self.temp_layer = nn.Sequential(
            nn.Linear(1, 8),
            nn.Tanh(),
            nn.Linear(8, 4)
        )

        # 固含量影响模型
        self.volume_layer = nn.Sequential(
            nn.Linear(2, 8),
            nn.Tanh(),
            nn.Linear(8, 4)
        )

        # 剪切稀化模型
        self.shear_layer = nn.Sequential(
            nn.Linear(1, 8),
            nn.Tanh(),
            nn.Linear(8, 4)
        )

        # R值影响模型
        self.r_layer = nn.Sequential(
            nn.Linear(1, 8),
            nn.Tanh(),
            nn.Linear(8, 4)
        )

        # 时间影响模型
        self.time_layer = nn.Sequential(
            nn.Linear(2, 8),  # AP_time, TDL_time
            nn.Tanh(),
            nn.Linear(8, 4)
        )

        # 扭矩效应（直接使用）
        self.torque_effect_dim = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        注入物理知识

        参数:
            x: 输入参数 [batch_size, 8]
            顺序: [AP_time, TDL_time, rpm, temperature, max_torque,
                  volume_fraction, AP_volume_fraction, R]

        返回:
            物理特征向量 [batch_size, 21]  # 5个4维 + 1个1维
        """
        # 提取各个物理参数
        ap_time = x[:, 0:1]  # AP_time
        tdl_time = x[:, 1:2]  # TDL_time
        rpm = x[:, 2:3]  # 转速
        temperature = x[:, 3:4]  # 温度
        max_torque = x[:, 4:5]  # 最大扭矩
        volume_frac = x[:, 5:6]  # 总固含量
        ap_volume_frac = x[:, 6:7]  # AP固含量
        r_value = x[:, 7:8]  # R值

        # 计算各个物理效应
        temp_effect = self.temp_layer(temperature)  # [batch_size, 4]
        shear_effect = self.shear_layer(rpm)  # [batch_size, 4]
        r_effect = self.r_layer(r_value)  # [batch_size, 4]

        # 时间效应
        time_params = torch.cat([ap_time, tdl_time], dim=1)
        time_effect = self.time_layer(time_params)  # [batch_size, 4]

        # 固含量效应
        volume_params = torch.cat([volume_frac, ap_volume_frac], dim=1)
        volume_effect = self.volume_layer(volume_params)  # [batch_size, 4]

        # 扭矩效应（归一化）
        torque_effect = max_torque / 2000.0  # [batch_size, 1]

        # 合并所有物理效应
        physics_features = torch.cat([
            temp_effect, shear_effect, r_effect,
            time_effect, volume_effect, torque_effect
        ], dim=1)  # [batch_size, 21]

        return physics_features


class PhysicsRuleChecker(nn.Module):
    """物理规则检查器"""

    def forward(self, x_params: torch.Tensor, y_viscosity: torch.Tensor) -> torch.Tensor:
        """
        检查物理规则是否满足

        规则：
        1. AP粘度 > TDL粘度
        2. 粘度比在合理范围 (0.05-0.7)
        3. R值越大，TDL粘度越低
        4. 温度越高，粘度越低
        """
        batch_size = x_params.shape[0]

        # 提取参数
        ap_viscosity = y_viscosity[:, 0]
        tdl_viscosity = y_viscosity[:, 1]

        temperature = x_params[:, 3]
        r_value = x_params[:, 7]

        # 规则1: AP粘度 > TDL粘度
        rule1_score = (ap_viscosity > tdl_viscosity).float().unsqueeze(1)

        # 规则2: 粘度比在合理范围
        viscosity_ratio = tdl_viscosity / (ap_viscosity + 1e-8)
        rule2_score = ((viscosity_ratio > 0.05) & (viscosity_ratio < 0.7)).float().unsqueeze(1)

        # 规则3: R值越大，TDL粘度越低（批次内相关性）
        # 计算批次内的负相关性
        r_normalized = (r_value - r_value.mean()) / (r_value.std() + 1e-8)
        tdl_normalized = (tdl_viscosity - tdl_viscosity.mean()) / (tdl_viscosity.std() + 1e-8)
        correlation = -torch.mean(r_normalized * tdl_normalized)  # 负相关
        rule3_score = torch.sigmoid(correlation * 10).expand(batch_size, 1)

        # 规则4: 温度越高，粘度越低（批次内相关性）
        temp_normalized = (temperature - temperature.mean()) / (temperature.std() + 1e-8)
        ap_normalized = (ap_viscosity - ap_viscosity.mean()) / (ap_viscosity.std() + 1e-8)
        temp_correlation = -torch.mean(temp_normalized * ap_normalized)
        rule4_score = torch.sigmoid(temp_correlation * 10).expand(batch_size, 1)

        # 综合得分（平均）
        scores = (rule1_score + rule2_score + rule3_score + rule4_score) / 4.0

        return scores


class PhysicsConstraintLoss(nn.Module):
    """物理约束损失"""

    def forward(self, x_params: torch.Tensor, y_viscosity: torch.Tensor) -> torch.Tensor:
        """计算物理约束损失"""

        # 提取参数
        ap_viscosity = y_viscosity[:, 0]
        tdl_viscosity = y_viscosity[:, 1]
        temperature = x_params[:, 3]
        r_value = x_params[:, 7]

        losses = []

        # 1. AP粘度 > TDL粘度
        ap_tdl_diff = ap_viscosity - tdl_viscosity
        loss1 = F.relu(1.0 - ap_tdl_diff).mean()  # 如果差值小于1，有损失

        # 2. 粘度比在合理范围 (0.05-0.7)
        viscosity_ratio = tdl_viscosity / (ap_viscosity + 1e-8)
        loss2_low = F.relu(0.05 - viscosity_ratio).mean()  # 低于0.05
        loss2_high = F.relu(viscosity_ratio - 0.7).mean()  # 高于0.7
        loss2 = loss2_low + loss2_high

        # 3. R值越大，TDL粘度越低（鼓励负相关）
        r_normalized = (r_value - r_value.mean()) / (r_value.std() + 1e-8)
        tdl_normalized = (tdl_viscosity - tdl_viscosity.mean()) / (tdl_viscosity.std() + 1e-8)
        correlation = torch.mean(r_normalized * tdl_normalized)
        loss3 = F.relu(correlation + 0.3)  # 鼓励相关系数小于-0.3

        # 4. 温度越高，粘度越低
        temp_normalized = (temperature - temperature.mean()) / (temperature.std() + 1e-8)
        ap_normalized = (ap_viscosity - ap_viscosity.mean()) / (ap_viscosity.std() + 1e-8)
        temp_correlation = torch.mean(temp_normalized * ap_normalized)
        loss4 = F.relu(temp_correlation + 0.2)  # 鼓励相关系数小于-0.2
        ratio = tdl_viscosity / (ap_viscosity + 1e-6)
        loss_ratio = F.relu(torch.abs(ratio - 0.3) - 0.1).mean()

        # 加权组合
        total_loss =0.25 * loss1 + 0.25 * loss2 + 0.2 * loss3 +0.2 * loss4 +0.1 * loss_ratio
        # === 新增：粘度比分布约束（0.2-0.4）===


        return total_loss


def build_shared_decoder(latent_dim: int, physics_feature_dim: int, output_dim: int) -> nn.Sequential:
    """
    VAE & GAN 共享的 Decoder 结构
    """
    return nn.Sequential(
        nn.Linear(latent_dim + physics_feature_dim, 64),
        nn.BatchNorm1d(64),
        nn.LeakyReLU(0.2),

        nn.Linear(64, 32),
        nn.BatchNorm1d(32),
        nn.LeakyReLU(0.2),

        nn.Linear(32, output_dim),
        nn.Sigmoid()
    )


# module2_ai_models/__init__.py
__all__ = ['PhysicsKnowledgeLayer', 'PhysicsRuleChecker', 'PhysicsConstraintLoss', 'build_shared_decoder']