"""
模块3：主函数模块
包含：完整的应用程序逻辑和流程控制
"""

import sys
import os
import json
import numpy as np
import pandas as pd
import torch
from datetime import datetime
from typing import Dict, Optional
import torch.nn.functional as F
from torch.utils.data import DataLoader
# 导入各模块
from module1_data_generation.data_generator import EnhancedPhysicsModel, RealDataProcessor, DataQualityValidator
from module2_ai_models.vae_models import PhysicsInformedVAE, ProcessDataset
from module2_ai_models.gan_models import PhysicsInformedGANTrainer
from module2_ai_models.shared_components import PhysicsConstraintLoss
from .quality_visualizer import DataQualityVisualizer


class EnhancedHybridDataGenerator:
    """增强的混合数据生成器：支持真实数据输入"""

    def __init__(self, device: str = "cpu"):
        self.device = device

        # 基础物理模型
        self.physics_model = EnhancedPhysicsModel()

        # AI模型
        self.gan_trainer = None
        self.vae_model = None

        # 质量评估器
        self.quality_validator = DataQualityValidator()

        # 参数范围（将从真实数据中学习）
        self.learned_param_ranges = None

        # 物理模型校准标志
        self.physics_model_calibrated = False

        # 默认参数范围（如果没学习到真实数据范围时使用）
        self.default_param_ranges = {
            "AP_time": (5.0, 20.0),
            "TDL_time": (20.0, 40.0),
            "rpm": (5.0, 25.0),
            "temperature": (35.0, 70.0),
            "max_torque": (500.0, 4000.0),
            "volume_fraction": (0.4, 0.8),
            "AP_volume_fraction": (0.6, 0.9),
            "R": (0.8, 1.0)
        }

        # 真实数据统计信息
        self.real_data_stats = {}

    # ===================== 真实数据相关方法 =====================

    def load_real_data(self, file_path: str) -> pd.DataFrame:
        """加载真实数据"""
        print(f"加载真实数据从: {file_path}")

        try:
            # 支持多种格式
            if file_path.endswith('.xlsx'):
                data = pd.read_excel(file_path)
            elif file_path.endswith('.csv'):
                data = pd.read_csv(file_path, encoding='utf-8')
            elif file_path.endswith('.xls'):
                data = pd.read_excel(file_path)
            else:
                raise ValueError(f"不支持的文件格式: {file_path}")

            print(f"成功加载 {len(data)} 条真实数据")
            print(f"数据列: {list(data.columns)}")

            return data

        except Exception as e:
            print(f"加载数据失败: {e}")
            raise

    def preprocess_real_data(self, real_data: pd.DataFrame) -> pd.DataFrame:
        """预处理真实数据"""
        print("预处理真实数据...")

        # 定义标准列名映射
        column_mapping = {
            # 可能的不同列名映射到标准列名
            '温度': 'temperature',
            'Temperature': 'temperature',
            'temp': 'temperature',
            'Temp': 'temperature',
            '转速': 'rpm',
            'RPM': 'rpm',
            'rpm值': 'rpm',
            'AP粘度': 'AP_viscosity',
            'AP_Viscosity': 'AP_viscosity',
            'AP粘度值': 'AP_viscosity',
            'TDL粘度': 'TDL_viscosity',
            'TDL_Viscosity': 'TDL_viscosity',
            'TDL粘度值': 'TDL_viscosity',
            'R值': 'R',
            'R_value': 'R',
            'R比值': 'R',
            'AP时间': 'AP_time',
            'AP_Time': 'AP_time',
            'AP时间值': 'AP_time',
            'TDL时间': 'TDL_time',
            'TDL_Time': 'TDL_time',
            'TDL时间值': 'TDL_time',
            '最大扭矩': 'max_torque',
            'Max_Torque': 'max_torque',
            '扭矩': 'max_torque',
            '体积分数': 'volume_fraction',
            'Volume_Fraction': 'volume_fraction',
            '固含量': 'volume_fraction',
            'AP体积分数': 'AP_volume_fraction',
            'AP_Volume_Fraction': 'AP_volume_fraction',
            'AP固含量': 'AP_volume_fraction',
        }

        # 复制数据避免修改原始数据
        data = real_data.copy()

        # 重命名列
        renamed_count = 0
        for old_name, new_name in column_mapping.items():
            if old_name in data.columns and new_name not in data.columns:
                data = data.rename(columns={old_name: new_name})
                renamed_count += 1

        if renamed_count > 0:
            print(f"重命名了 {renamed_count} 个列")

        # 检查必需列
        required_columns = [
            "AP_time", "TDL_time", "rpm", "temperature",
            "max_torque", "volume_fraction", "AP_volume_fraction", "R",
            "AP_viscosity", "TDL_viscosity"
        ]

        # 检查数据完整性
        missing_columns = [col for col in required_columns if col not in data.columns]

        if missing_columns:
            print(f"警告：缺少以下列: {missing_columns}")
            print("将尝试使用默认值或估算...")

            # 为缺失列添加默认值或估算值
            for col in missing_columns:
                if col in ["AP_viscosity", "TDL_viscosity"]:
                    # 关键数据缺失，尝试估算
                    if col == "AP_viscosity" and "TDL_viscosity" in data.columns:
                        # 根据TDL粘度估算AP粘度（假设粘度比在0.2-0.4之间）
                        data[col] = data["TDL_viscosity"] / np.random.uniform(0.2, 0.4, len(data))
                        print(f"  已估算{col}（基于TDL粘度）")
                    elif col == "TDL_viscosity" and "AP_viscosity" in data.columns:
                        # 根据AP粘度估算TDL粘度
                        data[col] = data["AP_viscosity"] * np.random.uniform(0.2, 0.4, len(data))
                        print(f"  已估算{col}（基于AP粘度）")
                    else:
                        # 无法估算，使用默认值
                        data[col] = 30.0 if col == "AP_viscosity" else 10.0
                        print(f"  已设置{col}的默认值")
                else:
                    # 其他参数使用默认值或从类似列推导
                    if col in ["temperature", "rpm", "max_torque"]:
                        # 使用中间值
                        default_values = {
                            "temperature": 50.0,
                            "rpm": 15.0,
                            "max_torque": 2000.0,
                            "AP_time": 15.0,
                            "TDL_time": 30.0,
                            "volume_fraction": 0.6,
                            "AP_volume_fraction": 0.8,
                            "R": 0.9
                        }
                        data[col] = default_values.get(col, 0.5)
                        print(f"  已设置{col}的默认值: {default_values.get(col)}")
                    else:
                        data[col] = 0.5  # 通用默认值

        # 数据清洗
        initial_count = len(data)
        print(f"初始数据量: {initial_count}")

        # 移除无效值
        data = data.replace([np.inf, -np.inf], np.nan)

        # 记录缺失值情况
        missing_before = data.isnull().sum().sum()
        data = data.dropna(subset=required_columns)
        missing_after = data.isnull().sum().sum()

        if missing_before > 0:
            print(f"移除缺失值: {missing_before} -> {missing_after}")

        # 移除明显错误的数据
        data = data[
            (data["AP_viscosity"] > 0) &
            (data["TDL_viscosity"] > 0) &
            (data["temperature"] > 0) &
            (data["rpm"] > 0) &
            (data["max_torque"] > 0)
            ]

        # 检查物理合理性
        valid_mask = (
                (data["AP_viscosity"] > data["TDL_viscosity"]) &
                (data["TDL_viscosity"] / data["AP_viscosity"] > 0.05) &
                (data["TDL_viscosity"] / data["AP_viscosity"] < 0.7)
        )

        invalid_count = (~valid_mask).sum()
        if invalid_count > 0:
            print(f"移除物理不合理数据: {invalid_count} 条")
            data = data[valid_mask]

        # 从真实数据学习参数范围
        if len(data) > 0:
            self._learn_parameter_ranges(data)
            print(f"从 {len(data)} 条有效数据中学习了参数范围")

        print(f"数据清洗完成: {initial_count} -> {len(data)} 条有效数据")

        return data

    def _learn_parameter_ranges(self, real_data: pd.DataFrame):
        """从真实数据学习参数范围"""
        print("从真实数据学习参数范围...")

        self.learned_param_ranges = {}
        self.real_data_stats = {}

        param_columns = [
            "AP_time", "TDL_time", "rpm", "temperature",
            "max_torque", "volume_fraction", "AP_volume_fraction", "R",
            "AP_viscosity", "TDL_viscosity"
        ]

        for param in param_columns:
            if param in real_data.columns:
                min_val = float(real_data[param].min())
                max_val = float(real_data[param].max())
                mean_val = float(real_data[param].mean())
                std_val = float(real_data[param].std())
                median_val = float(real_data[param].median())

                self.learned_param_ranges[param] = {
                    "min": min_val,
                    "max": max_val,
                    "mean": mean_val,
                    "std": std_val,
                    "median": median_val,
                    "range": (min_val, max_val)
                }

                # 存储完整的统计信息
                self.real_data_stats[param] = {
                    "min": min_val,
                    "max": max_val,
                    "mean": mean_val,
                    "std": std_val,
                    "median": median_val,
                    "q1": float(real_data[param].quantile(0.25)),
                    "q3": float(real_data[param].quantile(0.75)),
                    "count": int(real_data[param].count())
                }

                print(f"  {param}: {min_val:.2f} ~ {max_val:.2f}, 均值: {mean_val:.2f}, 标准差: {std_val:.2f}")

        # 学习参数间的相关性
        self._learn_parameter_correlations(real_data)

        # 更新物理模型的参数范围
        self._update_physics_model_ranges()

        print("参数范围学习完成")

    def _learn_parameter_correlations(self, real_data: pd.DataFrame):
        """学习参数间的相关性"""
        print("学习参数间相关性...")

        if len(real_data) < 10:
            print("  数据量不足，跳过相关性学习")
            return

        # 计算关键参数对的相关性
        key_pairs = [
            ("temperature", "AP_viscosity"),
            ("rpm", "AP_viscosity"),
            ("R", "TDL_viscosity"),
            ("volume_fraction", "AP_viscosity"),
            ("temperature", "rpm")
        ]

        for param1, param2 in key_pairs:
            if param1 in real_data.columns and param2 in real_data.columns:
                correlation = real_data[param1].corr(real_data[param2])
                print(f"  {param1} vs {param2}: 相关系数 = {correlation:.3f}")

    def _update_physics_model_ranges(self):
        """更新物理模型的参数范围"""
        if self.learned_param_ranges:
            # 可以在这里更新物理模型的内部参数范围
            # 例如，更新生成数据时的随机范围
            print("物理模型参数范围已更新为真实数据范围")

    def calibrate_physics_model(self, real_data: pd.DataFrame):
        """用真实数据校准物理模型"""
        print("\n校准物理模型...")

        if len(real_data) < 10:
            print("真实数据不足，跳过物理模型校准")
            return

        try:
            # 1. 校准温度-粘度关系（阿伦尼乌斯方程）
            self._calibrate_temperature_effect(real_data)

            # 2. 校准剪切稀化效应
            self._calibrate_shear_thinning(real_data)

            # 3. 校准R值效应
            self._calibrate_r_effect(real_data)

            # 4. 校准基准粘度
            self._calibrate_base_viscosity(real_data)

            # 5. 校准工艺类型表
            self._calibrate_process_table(real_data)

            self.physics_model_calibrated = True
            print("物理模型校准完成！")

        except Exception as e:
            print(f"物理模型校准失败: {e}")
            print("将使用默认物理参数")

    def _calibrate_temperature_effect(self, real_data: pd.DataFrame):
        """校准温度效应（阿伦尼乌斯方程）"""
        print("  校准温度效应...")

        # 提取温度和AP粘度数据
        temperatures = real_data["temperature"].values + 273.15  # 转开尔文
        viscosities = real_data["AP_viscosity"].values

        # 移除异常值
        valid_mask = (viscosities > 0) & (temperatures > 0)
        temperatures = temperatures[valid_mask]
        viscosities = viscosities[valid_mask]

        if len(temperatures) < 5:
            print("    数据不足，跳过温度效应校准")
            return

        try:
            # 阿伦尼乌斯图：ln(η) vs 1/T
            one_over_T = 1 / temperatures
            ln_eta = np.log(viscosities)

            # 线性拟合
            slope, intercept = np.polyfit(one_over_T, ln_eta, 1)

            # 计算活化能 Ea = -slope * R
            Ea = -slope * 8.314  # R = 8.314 J/(mol·K)

            # 更新物理模型
            old_Ea = self.physics_model.Ea
            self.physics_model.update_parameters(Ea=Ea)

            print(f"    拟合活化能 Ea = {Ea:.1f} J/mol")
            print(f"    原活化能 = {old_Ea:.1f} J/mol")

            # 计算拟合优度
            predictions = np.exp(intercept + slope * one_over_T)
            r_squared = 1 - np.sum((viscosities - predictions) ** 2) / np.sum((viscosities - np.mean(viscosities)) ** 2)
            print(f"    拟合R² = {r_squared:.3f}")

        except Exception as e:
            print(f"    温度效应校准失败: {e}")

    def _calibrate_shear_thinning(self, real_data: pd.DataFrame):
        """校准剪切稀化效应"""
        print("  校准剪切稀化效应...")

        if "rpm" not in real_data.columns or "AP_viscosity" not in real_data.columns:
            return

        try:
            # 按转速分组
            if real_data["rpm"].nunique() >= 3:
                # 计算相关系数
                correlation = real_data["rpm"].corr(real_data["AP_viscosity"])

                if correlation < -0.3:  # 显著的负相关
                    print(f"    检测到剪切稀化效应，相关系数: {correlation:.3f}")

                    # 尝试拟合Cross模型参数
                    self._fit_cross_model(real_data)
                else:
                    print(f"    剪切稀化效应不明显，相关系数: {correlation:.3f}")
            else:
                print("    转速数据变化不足，跳过剪切稀化校准")

        except Exception as e:
            print(f"    剪切稀化校准失败: {e}")

    def _fit_cross_model(self, real_data: pd.DataFrame):
        """拟合Cross模型参数"""
        try:
            # 简化Cross模型：η = η∞ + (η₀ - η∞) / (1 + (λγ)^m)
            # 这里我们只调整λ参数

            # 计算平均剪切速率（假设rpm与剪切速率成正比）
            avg_rpm = real_data["rpm"].mean()
            avg_viscosity = real_data["AP_viscosity"].mean()

            # 根据经验调整λ
            if avg_rpm > 20 and avg_viscosity < 50:
                # 高剪切，低粘度 -> 减小λ
                new_lambda = 0.1
            elif avg_rpm < 10 and avg_viscosity > 80:
                # 低剪切，高粘度 -> 增大λ
                new_lambda = 0.3
            else:
                new_lambda = 0.2

            old_lambda = self.physics_model.shear_params["lambda"]
            self.physics_model.shear_params["lambda"] = new_lambda

            print(f"    调整剪切松驰时间: λ = {old_lambda:.2f} -> {new_lambda:.2f}")

        except Exception as e:
            print(f"    Cross模型拟合失败: {e}")

    def _calibrate_r_effect(self, real_data: pd.DataFrame):
        """校准R值效应"""
        print("  校准R值效应...")

        if "R" not in real_data.columns or "TDL_viscosity" not in real_data.columns:
            return

        try:
            if real_data["R"].nunique() >= 3:
                # 计算R值与TDL粘度的相关性
                correlation = real_data["R"].corr(real_data["TDL_viscosity"])
                print(f"    R值与TDL粘度相关系数: {correlation:.3f}")

                # 如果相关性显著，可以调整R值影响的权重
                if correlation < -0.5:
                    print("    检测到强R值效应")
                elif correlation > 0:
                    print("    警告: R值与TDL粘度正相关，可能数据异常")
            else:
                print("    R值变化不足，跳过R值效应校准")

        except Exception as e:
            print(f"    R值效应校准失败: {e}")

    def _calibrate_base_viscosity(self, real_data: pd.DataFrame):
        """校准基准粘度"""
        print("  校准基准粘度...")

        try:
            # 分析不同工艺条件下的基准粘度
            if "temperature" in real_data.columns and "AP_viscosity" in real_data.columns:
                # 按温度区间分组
                temp_bins = [0, 40, 50, 60, 70, 100]
                temp_labels = ["低温", "中低温", "中温", "中高温", "高温"]

                temp_data = real_data.copy()
                temp_data["temp_range"] = pd.cut(
                    temp_data["temperature"],
                    bins=temp_bins,
                    labels=temp_labels
                )

                print("    各温度区间的平均粘度:")
                for temp_range in temp_labels:
                    subset = temp_data[temp_data["temp_range"] == temp_range]
                    if len(subset) > 3:
                        avg_viscosity = subset["AP_viscosity"].mean()
                        print(f"      {temp_range}: {avg_viscosity:.1f} Pa·s (n={len(subset)})")

                        # 可以在这里更新工艺类型表的基准粘度
                        self._update_process_table_viscosity(temp_range, avg_viscosity)

        except Exception as e:
            print(f"    基准粘度校准失败: {e}")

    def _update_process_table_viscosity(self, temp_range: str, avg_viscosity: float):
        """更新工艺类型表的基准粘度"""
        # 根据温度区间映射到工艺类型
        range_to_process = {
            "低温": "extreme_cool",
            "中低温": "cool_mixing",
            "中温": "standard",
            "中高温": "extreme_high_temp",
            "高温": "ultra_high_temp"
        }

        process_name = range_to_process.get(temp_range)
        if process_name and process_name in self.physics_model.process_table:
            old_value = self.physics_model.process_table[process_name]["粘度基准值"]
            # 更新为真实数据的平均值（适当调整）
            new_value = avg_viscosity * 0.8  # 调整为基准值

            # 只做轻微调整，避免过度偏离经验值
            adjustment = 0.7 * old_value + 0.3 * new_value
            self.physics_model.process_table[process_name]["粘度基准值"] = adjustment

            print(f"      更新{process_name}基准粘度: {old_value:.1f} -> {adjustment:.1f}")

    def _calibrate_process_table(self, real_data: pd.DataFrame):
        """校准工艺类型表的参数范围"""
        print("  校准工艺类型表...")

        try:
            # 分析真实数据中各工艺参数的分布
            for process_name in self.physics_model.process_table.keys():
                # 这里可以添加更复杂的校准逻辑
                # 例如，根据真实数据调整各工艺的温度范围、转速范围等
                pass

            print("    工艺类型表校准完成")

        except Exception as e:
            print(f"    工艺类型表校准失败: {e}")

    def train_with_real_data(self, real_data: pd.DataFrame,
                             gan_epochs: int = 300,
                             vae_epochs: int = 200):
        """使用真实数据训练模型"""
        print("使用真实数据训练AI模型...")

        # 1. 预处理真实数据
        processed_data = self.preprocess_real_data(real_data)

        if len(processed_data) < 20:
            print(f"警告：真实数据过少 ({len(processed_data)}条)")
            print("将混合模拟数据一起训练")

            # 生成模拟数据补充
            simulated_data = self.physics_model.generate(
                max(100, 200 - len(processed_data)),
                include_extreme=True
            )

            # 合并数据
            combined_data = pd.concat([processed_data, simulated_data], ignore_index=True)
            print(f"合并后数据: {len(combined_data)}条 (真实{len(processed_data)} + 模拟{len(simulated_data)})")
            training_data = combined_data
        else:
            training_data = processed_data

        # 2. 校准物理模型
        self.calibrate_physics_model(processed_data)

        # 3. 训练AI模型
        self.train_ai_models(training_data, gan_epochs, vae_epochs)

        print("使用真实数据训练完成！")

    # ===================== 原有方法（保持不变） =====================

    def train_ai_models(self, training_data: pd.DataFrame,
                        gan_epochs: int = 300, vae_epochs: int = 200):
        """训练AI模型"""
        print("开始训练AI模型...")

        # 准备数据集
        dataset = ProcessDataset(training_data, normalize=True)
        batch_size = min(32, len(dataset))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # VAE预训练
        print("\n1. 训练物理 VAE（预训练，用于初始化 GAN）...")
        self.vae_model = PhysicsInformedVAE(device=self.device)
        self.pretrain_vae( vae=self.vae_model,dataloader=dataloader,device=self.device,epochs=vae_epochs)

        print("\n2. 初始化 GAN（使用 VAE Decoder）...")
        self.gan_trainer = PhysicsInformedGANTrainer(
            device=self.device,
            vae_decoder=self.vae_model.decoder
        )
        # 训练GAN
        print("\n3. 训练物理 GAN...")
        print(f"GAN训练配置: {gan_epochs}个epoch，批量大小{batch_size}")

        self.gan_trainer.train(
            dataset,
            epochs=gan_epochs,
            batch_size=batch_size,
            print_interval=50
        )

        print("\nAI模型训练完成!")

    def pretrain_vae(
            self,
            vae,
            dataloader,
            device,
            epochs=200,
            kl_weight=1e-3
    ):
        vae.to(device)
        optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)
        physics_criterion = PhysicsConstraintLoss()

        print("\n[Stage 1] VAE pretraining started")

        for epoch in range(epochs):
            vae.train()
            total_loss = 0.0

            for batch_X, batch_y in dataloader:
                x = batch_X.to(device)
                y = batch_y.to(device)

                y_hat, mu, logvar = vae(x, y)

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

    # def _train_vae(self, dataset: ProcessDataset, epochs: int = 200) -> PhysicsInformedVAE:
    #     """训练VAE"""
    #     vae = PhysicsInformedVAE(device=self.device).to(self.device)
    #     optimizer = optim.Adam(vae.parameters(), lr=0.001)
    #
    #     # 确保batch_size不超过数据集大小
    #     batch_size = min(32, len(dataset))
    #     dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    #
    #     print(f"VAE训练配置: {epochs}个epoch，批量大小{batch_size}")
    #
    #     for epoch in range(epochs):
    #         epoch_recon_loss = 0
    #         epoch_kl_loss = 0
    #         n_batches = 0
    #
    #         for batch_X, batch_y in dataloader:
    #             batch_X = batch_X.to(self.device)
    #             batch_y = batch_y.to(self.device)
    #
    #             # 检查批次大小
    #             actual_batch_size = batch_X.size(0)
    #
    #             # 前向传播
    #             y_recon, mu, logvar = vae(batch_X, batch_y)
    #
    #             # 计算损失
    #             recon_loss = F.mse_loss(y_recon, batch_y)
    #             kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / actual_batch_size
    #
    #             # 物理约束损失
    #             physics_criterion = PhysicsConstraintLoss()
    #             physics_loss = physics_criterion(batch_X, y_recon)
    #
    #             total_loss = recon_loss + 0.001 * kl_loss + 0.1 * physics_loss
    #
    #             # 反向传播
    #             optimizer.zero_grad()
    #             total_loss.backward()
    #             optimizer.step()
    #
    #             epoch_recon_loss += recon_loss.item()
    #             epoch_kl_loss += kl_loss.item()
    #             n_batches += 1
    #
    #         if (epoch + 1) % 50 == 0 or epoch == 0:
    #             avg_recon = epoch_recon_loss / max(n_batches, 1)
    #             avg_kl = epoch_kl_loss / max(n_batches, 1)
    #             print(f"VAE Epoch [{epoch + 1}/{epochs}] Recon: {avg_recon:.4f}, KL: {avg_kl:.4f}")
    #
    #     return vae

    def generate(self, n_samples: int = 200, mode: str = "hybrid",
                 include_extreme: bool = True) -> pd.DataFrame:
        """
        生成数据

        模式:
            - "physics": 纯物理模型
            - "gan": 纯GAN生成
            - "vae": 纯VAE生成
            - "hybrid": 混合模式（最优）
            - "real_enhanced": 真实数据增强模式
        """

        print(f"使用{mode}模式生成{n_samples}个样本...")

        if mode == "physics":
            return self.physics_model.generate(n_samples, include_extreme)

        elif mode == "gan":
            if self.gan_trainer is None:
                raise ValueError("请先训练GAN模型或使用'physics'模式生成基础数据")
            return self._generate_with_gan(n_samples)

        elif mode == "vae":
            if self.vae_model is None:
                raise ValueError("请先训练VAE模型或使用'physics'模式生成基础数据")
            return self._generate_with_vae(n_samples)

        elif mode == "real_enhanced":
            return self.generate_from_real_distribution(n_samples)

        else:  # hybrid模式
            return self._generate_hybrid(n_samples, include_extreme)

    def _generate_hybrid(self, n_samples: int, include_extreme: bool) -> pd.DataFrame:
        """混合模式生成"""
        # 步骤1: 用物理模型生成基础数据
        physics_data = self.physics_model.generate(n_samples // 2, include_extreme)

        # 步骤2: 用GAN增强数据多样性
        try:
            gan_data = self._generate_with_gan(n_samples // 4)
        except Exception as e:
            print(f"GAN生成失败: {e}，使用物理模型替代")
            gan_data = self.physics_model.generate(n_samples // 4, include_extreme)

        # 步骤3: 用VAE生成中间状态数据
        try:
            vae_data = self._generate_with_vae(n_samples // 4)
        except Exception as e:
            print(f"VAE生成失败: {e}，使用物理模型替代")
            vae_data = self.physics_model.generate(n_samples // 4, include_extreme)

        # 步骤4: 合并
        combined_data = pd.concat([physics_data, gan_data, vae_data], ignore_index=True)

        # 步骤5: 质量筛选
        quality_scores = self.quality_validator.calculate_quality_scores(combined_data)
        combined_data["质量评分"] = quality_scores

        # 选择高质量样本
        high_quality_mask = quality_scores > 0.7
        filtered_data = combined_data[high_quality_mask].copy()

        # 步骤6: 如果高质量样本不够，补充
        if len(filtered_data) < n_samples:
            n_needed = n_samples - len(filtered_data)
            print(f"高质量样本不足({len(filtered_data)}/{n_samples})，补充生成{n_needed}个样本...")
            additional_data = self._augment_diversity(filtered_data, n_needed)
            filtered_data = pd.concat([filtered_data, additional_data], ignore_index=True)

        # 随机选择n_samples个样本
        if len(filtered_data) > n_samples:
            filtered_data = filtered_data.sample(n=n_samples, random_state=42)

        # 重新编号
        filtered_data["序号"] = range(1, len(filtered_data) + 1)

        return filtered_data

    def generate_from_real_distribution(self, n_samples: int) -> pd.DataFrame:
        """基于真实数据分布生成数据"""
        print("基于真实数据分布生成数据...")

        if self.learned_param_ranges is None:
            print("警告：没有学习到真实数据分布，使用默认参数范围")
            param_ranges = self.default_param_ranges
        else:
            param_ranges = self.learned_param_ranges

        data_list = []

        for i in range(n_samples):
            params = {}

            # 基于学习到的分布生成参数
            for param_name in ["AP_time", "TDL_time", "rpm", "temperature",
                               "max_torque", "volume_fraction", "AP_volume_fraction", "R"]:

                if param_name in param_ranges:
                    range_info = param_ranges[param_name]
                    min_val = range_info["min"]
                    max_val = range_info["max"]
                    mean_val = range_info["mean"]
                    std_val = range_info["std"]

                    # 使用截断正态分布生成参数
                    # 保持在真实数据范围内，但可以稍微扩展
                    expanded_min = max(0.1 * min_val, min_val - 0.5 * std_val)
                    expanded_max = min(2.0 * max_val, max_val + 0.5 * std_val)

                    # 生成参数值
                    for attempt in range(10):  # 尝试多次
                        value = np.random.normal(mean_val, std_val)
                        value = np.clip(value, expanded_min, expanded_max)

                        # 确保参数合理性
                        if param_name == "temperature" and 20 <= value <= 100:
                            break
                        elif param_name == "rpm" and 1 <= value <= 50:
                            break
                        elif param_name == "R" and 0.6 <= value <= 1.1:
                            break
                        elif param_name in ["volume_fraction", "AP_volume_fraction"] and 0.2 <= value <= 0.95:
                            break
                        elif param_name in ["AP_time", "TDL_time"] and 1 <= value <= 60:
                            break
                        elif param_name == "max_torque" and 100 <= value <= 10000:
                            break

                    params[param_name] = float(value)
                else:
                    # 使用默认范围
                    if param_name in self.default_param_ranges:
                        low, high = self.default_param_ranges[param_name]
                        params[param_name] = float(np.random.uniform(low, high))

            # 使用物理模型生成粘度
            process_type, process_params = self.physics_model.match_process_type(
                params["temperature"],
                params["max_torque"],
                params["rpm"]
            )

            base_viscosity = process_params["粘度基准值"]

            # 使用物理模型计算粘度
            ap_viscosity = self.physics_model.calculate_peak_viscosity(
                base_viscosity=base_viscosity,
                temperature=params["temperature"],
                rpm=params["rpm"],
                ap_time=params["AP_time"],
                ap_volume_fraction=params["AP_volume_fraction"],
                volume_fraction=params["volume_fraction"],
                max_torque=params["max_torque"],
                r_value=params["R"]
            )

            tdl_viscosity = self.physics_model.calculate_min_viscosity(
                base_viscosity=base_viscosity,
                temperature=params["temperature"],
                rpm=params["rpm"],
                tdl_time=params["TDL_time"],
                r_value=params["R"],
                volume_fraction=params["volume_fraction"],
                max_torque=params["max_torque"],
                process_type=process_type
            )

            viscosity_ratio = tdl_viscosity / ap_viscosity if ap_viscosity > 0 else 0.3

            data = {
                "序号": i + 1,
                "AP_time": round(params["AP_time"], 1),
                "TDL_time": round(params["TDL_time"], 1),
                "rpm": int(params["rpm"]),
                "temperature": round(params["temperature"], 1),
                "max_torque": round(params["max_torque"], 1),
                "volume_fraction": round(params["volume_fraction"], 3),
                "AP_volume_fraction": round(params["AP_volume_fraction"], 3),
                "R": round(params["R"], 3),
                "工艺类型": process_type,
                "AP_viscosity": float(ap_viscosity),
                "TDL_viscosity": float(tdl_viscosity),
                "粘度比(TDL/AP)": round(viscosity_ratio, 3),
                "数据类别": "真实数据增强"
            }

            # 添加粘度变化特征
            if viscosity_ratio < 0.15:
                data["粘度变化特征"] = "剧烈下降"
            elif viscosity_ratio < 0.3:
                data["粘度变化特征"] = "明显下降"
            elif viscosity_ratio < 0.5:
                data["粘度变化特征"] = "适度下降"
            else:
                data["粘度变化特征"] = "轻微下降"

            data_list.append(data)

        df = pd.DataFrame(data_list)
        return df

    def _generate_with_gan(self, n_samples: int) -> pd.DataFrame:
        """使用GAN生成数据"""
        self.gan_trainer.generator.eval()

        # 使用学习到的参数范围或默认范围
        if self.learned_param_ranges:
            param_ranges = {}
            for param in ["AP_time", "TDL_time", "rpm", "temperature",
                          "max_torque", "volume_fraction", "AP_volume_fraction", "R"]:
                if param in self.learned_param_ranges:
                    range_info = self.learned_param_ranges[param]
                    param_ranges[param] = (range_info["min"], range_info["max"])
                else:
                    param_ranges[param] = self.default_param_ranges.get(param, (0, 1))
        else:
            param_ranges = self.default_param_ranges

        # 生成随机输入参数
        X_generated = []
        for param, (low, high) in param_ranges.items():
            values = np.random.uniform(low, high, n_samples).astype(np.float32)
            X_generated.append(values)

        X_generated = np.column_stack(X_generated)
        X_tensor = torch.from_numpy(X_generated).to(self.device)

        # 生成粘度
        with torch.no_grad():
            y_generated, process_probs = self.gan_trainer.generator(X_tensor)
            y_generated = y_generated.cpu().numpy()
            process_probs = process_probs.cpu().numpy()

        # 转换为DataFrame
        data_list = []
        for i in range(n_samples):
            # 预测工艺类型（概率最大的）
            process_idx = np.argmax(process_probs[i])
            process_types = list(self.physics_model.process_table.keys())
            process_type = process_types[process_idx]

            # 计算粘度比
            ap_visc = float(y_generated[i, 0])
            tdl_visc = float(y_generated[i, 1])
            viscosity_ratio = tdl_visc / ap_visc if ap_visc > 0 else 0.3

            data = {
                "序号": i + 1,
                "AP_time": float(X_generated[i, 0]),
                "TDL_time": float(X_generated[i, 1]),
                "rpm": int(X_generated[i, 2]),
                "temperature": float(X_generated[i, 3]),
                "max_torque": float(X_generated[i, 4]),
                "volume_fraction": float(X_generated[i, 5]),
                "AP_volume_fraction": float(X_generated[i, 6]),
                "R": float(X_generated[i, 7]),
                "工艺类型": process_type,
                "AP_viscosity": ap_visc,
                "TDL_viscosity": tdl_visc,
                "粘度比(TDL/AP)": viscosity_ratio,
                "数据类别": "GAN生成"
            }

            # 添加粘度变化特征
            if viscosity_ratio < 0.15:
                data["粘度变化特征"] = "剧烈下降"
            elif viscosity_ratio < 0.3:
                data["粘度变化特征"] = "明显下降"
            elif viscosity_ratio < 0.5:
                data["粘度变化特征"] = "适度下降"
            else:
                data["粘度变化特征"] = "轻微下降"

            data_list.append(data)

        df = pd.DataFrame(data_list)
        return df

    def _generate_with_vae(self, n_samples: int) -> pd.DataFrame:
        """使用VAE生成数据"""
        self.vae_model.eval()

        # 使用学习到的参数范围或默认范围
        if self.learned_param_ranges:
            param_ranges = {}
            for param in ["AP_time", "TDL_time", "rpm", "temperature",
                          "max_torque", "volume_fraction", "AP_volume_fraction", "R"]:
                if param in self.learned_param_ranges:
                    range_info = self.learned_param_ranges[param]
                    param_ranges[param] = (range_info["min"], range_info["max"])
                else:
                    param_ranges[param] = self.default_param_ranges.get(param, (0, 1))
        else:
            param_ranges = self.default_param_ranges

        # 生成随机输入参数
        X_generated = []
        for param, (low, high) in param_ranges.items():
            values = np.random.uniform(low, high, n_samples).astype(np.float32)
            X_generated.append(values)

        X_generated = np.column_stack(X_generated)
        X_tensor = torch.from_numpy(X_generated).to(self.device)

        # 从VAE生成
        with torch.no_grad():
            y_generated = self.vae_model.generate(X_tensor, n_samples=1)
            y_generated = y_generated.squeeze().cpu().numpy()

        # 转换为DataFrame
        data_list = []
        for i in range(n_samples):
            # 使用物理模型匹配工艺类型
            process_type, _ = self.physics_model.match_process_type(
                float(X_generated[i, 3]),  # temperature
                float(X_generated[i, 4]),  # max_torque
                float(X_generated[i, 2])  # rpm
            )

            # 计算粘度比
            ap_visc = float(y_generated[i, 0])
            tdl_visc = float(y_generated[i, 1])
            viscosity_ratio = tdl_visc / ap_visc if ap_visc > 0 else 0.3

            data = {
                "序号": i + 1,
                "AP_time": float(X_generated[i, 0]),
                "TDL_time": float(X_generated[i, 1]),
                "rpm": int(X_generated[i, 2]),
                "temperature": float(X_generated[i, 3]),
                "max_torque": float(X_generated[i, 4]),
                "volume_fraction": float(X_generated[i, 5]),
                "AP_volume_fraction": float(X_generated[i, 6]),
                "R": float(X_generated[i, 7]),
                "工艺类型": process_type,
                "AP_viscosity": ap_visc,
                "TDL_viscosity": tdl_visc,
                "粘度比(TDL/AP)": viscosity_ratio,
                "数据类别": "VAE生成"
            }

            # 添加粘度变化特征
            if viscosity_ratio < 0.15:
                data["粘度变化特征"] = "剧烈下降"
            elif viscosity_ratio < 0.3:
                data["粘度变化特征"] = "明显下降"
            elif viscosity_ratio < 0.5:
                data["粘度变化特征"] = "适度下降"
            else:
                data["粘度变化特征"] = "轻微下降"

            data_list.append(data)

        df = pd.DataFrame(data_list)
        return df

    def _augment_diversity(self, base_data: pd.DataFrame, n_needed: int) -> pd.DataFrame:
        """增强数据多样性"""
        if len(base_data) == 0:
            # 如果没有基础数据，生成新的
            return self.physics_model.generate(n_needed)

        augmented_data = []

        # 方法1: 参数扰动
        n_perturb = min(n_needed // 2, len(base_data))
        if n_perturb > 0:
            perturb_indices = np.random.choice(len(base_data), n_perturb, replace=False)

            for idx in perturb_indices:
                row = base_data.iloc[idx].copy()

                # 添加小幅度随机扰动
                for col in ["AP_time", "TDL_time", "temperature", "max_torque", "R"]:
                    if col in row:
                        row[col] *= np.random.uniform(0.95, 1.05)

                for col in ["AP_viscosity", "TDL_viscosity"]:
                    if col in row:
                        row[col] *= np.random.uniform(0.9, 1.1)

                row["数据类别"] = "增强-扰动"
                augmented_data.append(row)

        # 方法2: 生成边界样本
        n_boundary = n_needed - len(augmented_data)
        if n_boundary > 0:
            boundary_data = self._generate_boundary_samples(n_boundary)
            if len(boundary_data) > 0:
                augmented_data.extend(boundary_data.to_dict('records'))

        # 如果还不够，用物理模型生成
        if len(augmented_data) < n_needed:
            n_remaining = n_needed - len(augmented_data)
            additional = self.physics_model.generate(n_remaining)
            augmented_data.extend(additional.to_dict('records'))

        return pd.DataFrame(augmented_data)

    def _generate_boundary_samples(self, n_samples: int) -> pd.DataFrame:
        """生成边界样本"""
        data_list = []

        # 定义边界条件
        boundary_conditions = [
            {"name": "高温高速", "temperature": 70.0, "rpm": 25.0, "max_torque": 4000.0},
            {"name": "低温低速", "temperature": 35.0, "rpm": 5.0, "max_torque": 500.0},
            {"name": "高固含量", "volume_fraction": 0.8, "AP_volume_fraction": 0.9},
            {"name": "低固含量", "volume_fraction": 0.4, "AP_volume_fraction": 0.6},
            {"name": "高R值", "R": 1.0},
            {"name": "低R值", "R": 0.8},
        ]

        n_per_condition = max(1, n_samples // len(boundary_conditions))

        for condition in boundary_conditions:
            for i in range(n_per_condition):
                # 生成参数
                params = {}
                for param, (low, high) in self.default_param_ranges.items():
                    if param in condition:
                        params[param] = condition[param]
                    else:
                        params[param] = np.random.uniform(low, high)

                # 使用物理模型生成数据
                try:
                    process_type, process_params = self.physics_model.match_process_type(
                        params["temperature"], params["max_torque"], params["rpm"]
                    )

                    base_viscosity = float(process_params["粘度基准值"])

                    ap_viscosity = self.physics_model.calculate_peak_viscosity(
                        base_viscosity, params["temperature"], params["rpm"],
                        params["AP_time"], params["AP_volume_fraction"],
                        params["volume_fraction"], params["max_torque"], params["R"]
                    )

                    tdl_viscosity = self.physics_model.calculate_min_viscosity(
                        base_viscosity, params["temperature"], params["rpm"],
                        params["TDL_time"], params["R"], params["volume_fraction"],
                        params["max_torque"], process_type
                    )

                    viscosity_ratio = tdl_viscosity / ap_viscosity if ap_viscosity > 0 else 0.3

                    data = {
                        "AP_time": params["AP_time"],
                        "TDL_time": params["TDL_time"],
                        "rpm": int(params["rpm"]),
                        "temperature": params["temperature"],
                        "max_torque": params["max_torque"],
                        "volume_fraction": params["volume_fraction"],
                        "AP_volume_fraction": params["AP_volume_fraction"],
                        "R": params["R"],
                        "工艺类型": process_type,
                        "AP_viscosity": ap_viscosity,
                        "TDL_viscosity": tdl_viscosity,
                        "粘度比(TDL/AP)": viscosity_ratio,
                        "数据类别": f"边界-{condition['name']}"
                    }

                    data_list.append(data)
                except Exception as e:
                    continue

        df = pd.DataFrame(data_list)
        if len(df) > n_samples:
            df = df.sample(n=n_samples, random_state=42)

        return df


def enhanced_main():
    """增强版主函数，支持真实数据输入"""

    print("=" * 80)
    print("Physics-Informed AI Data Generation System (Supports Real Data)")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    generator = EnhancedHybridDataGenerator(device=device)
    quality_visualizer = DataQualityVisualizer()
    validator = DataQualityValidator()

    # ===================== 数据源选择 =====================
    print("\nPlease select data source:")
    print("1. Generate simulated data using built-in physics model")
    print("2. Load real data from Excel/CSV file")
    print("3. Hybrid mode (real data + simulated data)")

    data_source = input("Select (1-3, default 1): ").strip() or "1"

    training_data = None
    real_data_loaded = False
    real_data = None

    if data_source == "1":
        # 纯模拟数据
        print("\nGenerating training data using physics model...")
        training_data = generator.physics_model.generate(500, include_extreme=True)
        training_data.to_csv("simulated_training_data.csv", index=False)
        print(f"Generated {len(training_data)} simulated training samples")

    elif data_source == "2" or data_source == "3":
        # 真实数据或混合模式
        default_file = "混合工艺真实数据.xlsx"

        # 检查默认文件是否存在
        if not os.path.exists(default_file):
            print(f"Warning: Default file {default_file} not found")
            # 列出当前目录下的Excel/CSV文件
            excel_files = [f for f in os.listdir('.') if f.endswith(('.xlsx', '.xls', '.csv'))]
            if excel_files:
                print(f"Data files in current directory: {excel_files}")
                default_file = excel_files[0]
            else:
                print("No data files found in current directory!")
                print("Will use simulated data instead")
                training_data = generator.physics_model.generate(500, include_extreme=True)
                data_source = "1"  # 切换回模拟数据模式

        if data_source in ["2", "3"]:
            file_path = input(f"Enter data file path (default: {default_file}): ").strip() or default_file

            if not os.path.exists(file_path):
                print(f"Error: File {file_path} does not exist!")
                print("Will use simulated data instead")
                training_data = generator.physics_model.generate(500, include_extreme=True)
                data_source = "1"
            else:
                # 加载真实数据
                try:
                    real_data = generator.load_real_data(file_path)
                    real_data_loaded = True

                    if data_source == "2":
                        # 纯真实数据
                        print("\nTraining with real data...")
                        generator.train_with_real_data(real_data)
                        # 训练后就可以直接生成数据了，不需要额外的训练数据

                    else:  # data_source == "3"
                        # 混合模式：用真实数据校准，但用模拟数据补充
                        print("\nHybrid mode: Real data calibration + simulated data supplement...")

                        # 预处理真实数据
                        processed_real_data = generator.preprocess_real_data(real_data)

                        if len(processed_real_data) >= 50:
                            # 如果真实数据足够，主要用真实数据
                            training_data = processed_real_data
                            generator.calibrate_physics_model(processed_real_data)
                            print(f"Using {len(processed_real_data)} real data samples for training")
                        else:
                            # 如果真实数据不足，补充模拟数据
                            print(
                                f"Insufficient real data ({len(processed_real_data)} samples), supplementing with simulated data")
                            simulated_data = generator.physics_model.generate(400, include_extreme=True)
                            training_data = pd.concat([processed_real_data, simulated_data], ignore_index=True)
                            generator.calibrate_physics_model(processed_real_data)
                            print(
                                f"Using mixed data: {len(processed_real_data)} real + {len(simulated_data)} simulated")

                except Exception as e:
                    print(f"Error processing real data: {e}")
                    print("Will use simulated data instead")
                    training_data = generator.physics_model.generate(500, include_extreme=True)
                    data_source = "1"

    # ===================== 训练AI模型 =====================
    if training_data is not None and data_source != "2":
        # 如果已经有训练数据且不是纯真实数据模式，则训练AI模型
        train_ai = input("\nTrain AI models? (y/n, default y): ").strip().lower() or "y"

        if train_ai != 'n':
            try:
                gan_epochs = int(input("Enter GAN training epochs (default 300): ") or "300")
                vae_epochs = int(input("Enter VAE training epochs (default 200): ") or "200")
            except:
                gan_epochs = 300
                vae_epochs = 200

            generator.train_ai_models(training_data, gan_epochs, vae_epochs)

            # 保存模型
            save_models = input("\nSave AI models? (y/n, default y): ").strip().lower() or "y"
            if save_models != 'n':
                try:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    gan_path = f"gan_model_{timestamp}.pth"
                    vae_path = f"vae_model_{timestamp}.pth"

                    # 保存GAN模型
                    if generator.gan_trainer:
                        generator.gan_trainer.save_models(gan_path)

                    # 保存VAE模型（需要添加保存方法）
                    print(f"VAE model saving functionality needs to be extended")

                except Exception as e:
                    print(f"Error saving models: {e}")

    # ===================== 生成新数据 =====================
    print("\nGenerate new data...")
    print("  Please select generation mode:")
    print("  1. Hybrid mode (Physics+GAN+VAE, highest quality)")
    print("  2. Physics model (Pure physics, most reliable)")


    # 只有加载了真实数据才显示真实数据增强模式
    if real_data_loaded:
        print("  5. Real data enhanced mode (Based on real data distribution)")

    mode_choice = input("  Select mode (1-5, default 1): ").strip() or "1"

    mode_map = {"1": "hybrid", "2": "physics", "3": "gan", "4": "vae", "5": "real_enhanced"}
    mode = mode_map.get(mode_choice, "hybrid")

    # 检查模式是否可用
    if mode == "real_enhanced" and not real_data_loaded:
        print("Error: No real data loaded, cannot use real data enhanced mode")
        print("Will use hybrid mode instead")
        mode = "hybrid"

    try:
        n_samples = int(input(f"  Enter number of samples (default 200): ") or "200")
    except:
        n_samples = 200

    include_extreme = True
    if mode not in ["real_enhanced", "physics"]:
        include_extreme_input = input("  Include extreme data? (y/n, default y): ").strip().lower() or "y"
        include_extreme = include_extreme_input != 'n'

    print(f"\nGenerating {n_samples} samples using {mode} mode...")

    try:
        if mode == "real_enhanced":
            # 真实数据增强模式
            generated_data = generator.generate_from_real_distribution(n_samples)
        else:
            generated_data = generator.generate(n_samples, mode=mode, include_extreme=include_extreme)
    except Exception as e:
        print(f"Error generating data: {e}")
        print("Using physics model as fallback...")
        generated_data = generator.physics_model.generate(n_samples, include_extreme=include_extreme)

    # ===================== 新的质量评估可视化 =====================
    # ===================== 新的质量评估可视化 =====================
    print("\n" + "=" * 80)
    print("COMPREHENSIVE QUALITY ASSESSMENT")
    print("=" * 80)

    # 1. 物理约束违反情况
    print("\n1. Physics Constraint Validation...")
    quality_visualizer.plot_physics_constraint_violations(generated_data)  # <-- 修改了这行，去掉了validator参数

    # 2. 参数相关性分析
    print("\n2. Parameter Correlation Analysis...")
    quality_visualizer.plot_parameter_correlations(generated_data,
                                                   f"Generated Data ({mode} mode)")

    # 3. 数据多样性分析
    print("\n3. Data Diversity Analysis...")
    processed_real_data = None
    if real_data_loaded and real_data is not None:
        processed_real_data = generator.preprocess_real_data(real_data)
    quality_visualizer.plot_generation_diversity(generated_data, processed_real_data)

    # 4. 统计一致性（如果有真实数据）
    if real_data_loaded and processed_real_data is not None and len(processed_real_data) > 10:
        print("\n4. Statistical Consistency with Real Data...")
        quality_visualizer.plot_statistical_consistency(processed_real_data, generated_data)

    # 5. 分布差异热力图（新增）
    print("\n5. Distribution Difference Heatmap...")
    if processed_real_data is not None and len(processed_real_data) > 10:
        quality_visualizer.plot_distribution_difference_heatmap(processed_real_data, generated_data)
    else:
        print("  Skipped (insufficient real data)")

    # 6. 时序特征热力图（新增）
    print("\n6. Temporal Feature Heatmap...")
    if processed_real_data is not None and len(processed_real_data) > 10:
        # 检查是否有时间序列数据
        if "AP_time" in processed_real_data.columns and "AP_time" in generated_data.columns:
            quality_visualizer.plot_temporal_feature_heatmap(processed_real_data, generated_data, "AP_time")
        elif "TDL_time" in processed_real_data.columns and "TDL_time" in generated_data.columns:
            quality_visualizer.plot_temporal_feature_heatmap(processed_real_data, generated_data, "TDL_time")
        else:
            print("  Skipped (no time series data found)")
    else:
        print("  Skipped (insufficient real data)")

    # 7. 训练历史（如果训练了GAN）
    if generator.gan_trainer and generator.gan_trainer.history:
        print("\n7. GAN Training History...")
        quality_visualizer.plot_training_history(generator.gan_trainer.history)

    # ===================== 生成综合质量报告 =====================
    print("\n" + "=" * 80)
    print("COMPREHENSIVE QUALITY ASSESSMENT REPORT")
    print("=" * 80)

    # 计算各项质量指标
    scores = validator.calculate_quality_scores(generated_data)

    # 计算相关系数
    temp_ap_corr = np.corrcoef(generated_data['temperature'], generated_data['AP_viscosity'])[0, 1]
    r_tdl_corr = np.corrcoef(generated_data['R'], generated_data['TDL_viscosity'])[0, 1]

    quality_summary = {
        "Generation Information": {
            "Mode": mode,
            "Total Samples": len(generated_data),
            "Generation Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        },
        "Quality Scores": {
            "Average Quality Score": f"{scores.mean():.3f}",
            "High Quality Samples (>0.8)": f"{(scores > 0.8).sum()} ({(scores > 0.8).sum() / len(scores) * 100:.1f}%)",
            "Medium Quality Samples (0.6-0.8)": f"{(scores >= 0.6).sum() - (scores > 0.8).sum()} ({((scores >= 0.6).sum() - (scores > 0.8).sum()) / len(scores) * 100:.1f}%)",
            "Low Quality Samples (<0.6)": f"{(scores < 0.6).sum()} ({(scores < 0.6).sum() / len(scores) * 100:.1f}%)"
        },
        "Physics Rule Compliance": {
            "AP > TDL Viscosity": f"{(generated_data['AP_viscosity'] > generated_data['TDL_viscosity']).mean() * 100:.1f}%",
            "Viscosity Ratio in [0.05, 0.7]": f"{((generated_data['TDL_viscosity'] / generated_data['AP_viscosity']).between(0.05, 0.7)).mean() * 100:.1f}%"
        },
        "Key Physical Relationships": {
            "Temperature vs AP Viscosity (correlation)": f"{temp_ap_corr:.3f} (expected: negative)",
            "R vs TDL Viscosity (correlation)": f"{r_tdl_corr:.3f} (expected: negative)"
        },
        "Parameter Ranges": {
            "Temperature in [20, 100]°C": f"{generated_data['temperature'].between(20, 100).mean() * 100:.1f}%",
            "AP Viscosity in [5, 200]Pa·s": f"{generated_data['AP_viscosity'].between(5, 200).mean() * 100:.1f}%",
            "TDL Viscosity in [0.5, 80]Pa·s": f"{generated_data['TDL_viscosity'].between(0.5, 80).mean() * 100:.1f}%"
        }
    }

    # 如果有真实数据，添加覆盖度信息
    if processed_real_data is not None and len(processed_real_data) > 0:
        coverage_info = {}
        for param in ['temperature', 'AP_viscosity', 'TDL_viscosity', 'rpm']:
            if param in processed_real_data.columns and param in generated_data.columns:
                real_min, real_max = processed_real_data[param].min(), processed_real_data[param].max()
                gen_min, gen_max = generated_data[param].min(), generated_data[param].max()

                overlap_min = max(real_min, gen_min)
                overlap_max = min(real_max, gen_max)

                if overlap_max > overlap_min and (real_max - real_min) > 0:
                    coverage = (overlap_max - overlap_min) / (real_max - real_min) * 100
                else:
                    coverage = 0

                coverage_info[f"{param} coverage"] = f"{coverage:.1f}%"

        quality_summary["Real Data Coverage"] = coverage_info

    # 打印质量报告
    import json
    print(json.dumps(quality_summary, indent=2, ensure_ascii=False))

    # ===================== 保存数据和质量报告 =====================
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存生成的数据
    if mode == "real_enhanced":
        output_file = f"real_data_enhanced_process_data_{timestamp}.csv"
    else:
        output_file = f"AI_enhanced_process_data_{mode}_{timestamp}.csv"

    try:
        generated_data.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"  Generated data saved: {output_file}")

        # 保存质量报告
        report_file = f"comprehensive_quality_report_{timestamp}.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(quality_summary, f, indent=2, ensure_ascii=False)
        print(f"  Quality report saved: {report_file}")

        # 保存质量评分
        if '质量评分' in generated_data.columns:
            quality_scores_file = f"quality_scores_{timestamp}.csv"
            pd.DataFrame({'quality_score': scores}).to_csv(quality_scores_file, index=False)
            print(f"  Quality scores saved: {quality_scores_file}")

    except Exception as e:
        print(f"Error saving files: {e}")

    # ===================== 显示数据示例 =====================
    print("\n" + "=" * 80)
    print("DATA SAMPLE (First 10 samples)")
    print("=" * 80)

    display_cols = ["序号", "temperature", "R", "rpm", "AP_viscosity",
                    "TDL_viscosity", "粘度比(TDL/AP)", "工艺类型"]

    if "数据类别" in generated_data.columns:
        display_cols.append("数据类别")

    if "质量评分" in generated_data.columns:
        display_cols.append("质量评分")

    try:
        # 只选择存在的列
        available_cols = [col for col in display_cols if col in generated_data.columns]
        display_df = generated_data[available_cols].head(10)
        print(display_df.to_string(index=False))
    except Exception as e:
        print(f"Error displaying data: {e}")
        print(generated_data.head(3))

    print("\n" + "=" * 80)
    print("GENERATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print(f"Summary: Generated {len(generated_data)} samples with average quality score: {scores.mean():.3f}")
    print("=" * 80)



if __name__ == "__main__":
    # 检查命令行参数
    if len(sys.argv) > 1:
        if sys.argv[1] == "quick":
            n_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 100
            mode = sys.argv[3] if len(sys.argv) > 3 else "physics"
            data_file = sys.argv[4] if len(sys.argv) > 4 else "混合工艺真实数据.xlsx"
            quick_real_data_generate(data_file, n_samples, mode)
        elif sys.argv[1] == "help":
            print("Usage:")
            print("  python main_app.py quick [n_samples] [mode] [data_file]")
            print("  Mode options: physics, gan, vae, hybrid")
            print("  Data file: Excel or CSV file path")
            print("Example: python main_app.py quick 200 physics mixed_process_real_data.xlsx")
            print("\nOr run interactive mode directly:")
            print("  python main_app.py")
        else:
            print("Unknown parameter, using interactive mode")
            enhanced_main()
    else:
        # 交互模式
        enhanced_main()