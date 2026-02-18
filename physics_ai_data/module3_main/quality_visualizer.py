"""
模块3：质量可视化工具
包含：各种数据质量评估图表
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import warnings
from typing import Dict
from module1_data_generation.data_generator import EnhancedPhysicsModel, RealDataProcessor, DataQualityValidator
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

class DataQualityValidator:
    """数据质量验证器"""

    def calculate_quality_scores(self, data: pd.DataFrame) -> np.ndarray:
        """计算每个样本的质量评分"""
        n_samples = len(data)
        scores = np.ones(n_samples)

        # 检查物理规则
        scores *= self._check_physics_rules(data)

        # 检查参数范围
        scores *= self._check_parameter_ranges(data)

        # 检查粘度比
        scores *= self._check_viscosity_ratio(data)

        # 检查工艺类型一致性
        scores *= self._check_process_consistency(data)

        return scores

    def _check_physics_rules(self, data: pd.DataFrame) -> np.ndarray:
        """检查物理规则"""
        n_samples = len(data)
        scores = np.ones(n_samples)

        # 规则1: AP粘度 > TDL粘度
        rule1_score = (data["AP_viscosity"] > data["TDL_viscosity"]).astype(float)
        scores *= rule1_score

        # 规则2: 粘度比合理 (0.05-0.7)
        viscosity_ratio = data["TDL_viscosity"] / data["AP_viscosity"]
        rule2_score = ((viscosity_ratio > 0.05) & (viscosity_ratio < 0.7)).astype(float)
        scores *= rule2_score

        # 规则3: 温度与粘度负相关（样本级近似）
        # 计算每个样本与整体趋势的一致性
        if n_samples > 1:
            temp_mean = data["temperature"].mean()
            ap_mean = data["AP_viscosity"].mean()

            for i in range(n_samples):
                temp_diff = data.iloc[i]["temperature"] - temp_mean
                ap_diff = data.iloc[i]["AP_viscosity"] - ap_mean
                # 如果温度高但粘度也高，扣分
                if temp_diff > 0 and ap_diff > 0:
                    scores[i] *= 0.8
                elif temp_diff < 0 and ap_diff < 0:
                    scores[i] *= 0.8

        return scores

    def _check_parameter_ranges(self, data: pd.DataFrame) -> np.ndarray:
        """检查参数范围"""
        n_samples = len(data)
        scores = np.ones(n_samples)

        # 定义合理范围
        param_ranges = {
            "AP_time": (2.0, 30.0),
            "TDL_time": (10.0, 60.0),
            "rpm": (1.0, 50.0),
            "temperature": (20.0, 100.0),
            "max_torque": (100.0, 10000.0),
            "volume_fraction": (0.2, 0.95),
            "AP_volume_fraction": (0.2, 0.95),
            "R": (0.65, 1.1),
            "AP_viscosity": (5.0, 200.0),
            "TDL_viscosity": (0.5, 80.0),
        }

        for param, (low, high) in param_ranges.items():
            if param in data.columns:
                param_scores = ((data[param] >= low) & (data[param] <= high)).astype(float)
                scores *= param_scores

        return scores

    def _check_viscosity_ratio(self, data: pd.DataFrame) -> np.ndarray:
        """检查粘度比"""
        viscosity_ratio = data["TDL_viscosity"] / data["AP_viscosity"]

        # 理想范围: 0.15-0.35
        ideal_scores = np.ones(len(data))
        for i, ratio in enumerate(viscosity_ratio):
            if 0.15 <= ratio <= 0.35:
                ideal_scores[i] = 1.0
            elif 0.05 <= ratio < 0.15 or 0.35 < ratio <= 0.5:
                ideal_scores[i] = 0.8
            else:
                ideal_scores[i] = 0.6

        return ideal_scores

    def _check_process_consistency(self, data: pd.DataFrame) -> np.ndarray:
        """检查工艺类型一致性"""
        n_samples = len(data)
        scores = np.ones(n_samples)

        # 工艺类型与参数的匹配度检查
        process_table = EnhancedPhysicsModel().process_table

        for i, row in data.iterrows():
            if "工艺类型" in row:
                process_type = row["工艺类型"]
                if process_type in process_table:
                    params = process_table[process_type]

                    # 检查温度范围
                    temp_min, temp_max = params["温度范围"]
                    temp = row["temperature"]
                    if temp_min <= temp <= temp_max:
                        scores[i] *= 1.0
                    else:
                        # 计算偏离程度
                        temp_center = (temp_min + temp_max) / 2
                        temp_range = temp_max - temp_min
                        deviation = abs(temp - temp_center) / temp_range
                        scores[i] *= max(0, 1 - deviation)

        return scores

    def generate_validation_report(self, data: pd.DataFrame) -> Dict:
        """生成验证报告"""
        scores = self.calculate_quality_scores(data)

        report = {
            "总体统计": {
                "样本总数": len(data),
                "平均质量评分": float(scores.mean()),
                "高质量样本比例(>0.8)": float((scores > 0.8).sum() / len(data)),
                "中等质量样本比例(0.6-0.8)": float(((scores >= 0.6) & (scores <= 0.8)).sum() / len(data)),
                "低质量样本比例(<0.6)": float((scores < 0.6).sum() / len(data))
            },
            "物理规则检查": {
                "AP粘度>TDL粘度比例": float((data["AP_viscosity"] > data["TDL_viscosity"]).sum() / len(data)),
                "粘度比合理比例": float(
                    ((data["TDL_viscosity"] / data["AP_viscosity"]).between(0.05, 0.7)).sum() / len(data))
            },
            "参数范围检查": {
                "参数越界样本数": int((scores == 0).sum())
            }
        }

        return report
class DataQualityVisualizer:
    """数据质量可视化工具 - 专门评估生成数据质量"""

    @staticmethod
    def plot_physics_constraint_violations(data: pd.DataFrame):
        """绘制物理约束违反情况"""
        # 创建validator实例
        validator = DataQualityValidator()
        scores = validator.calculate_quality_scores(data)

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # 1. 质量评分分布
        axes[0, 0].hist(scores, bins=20, alpha=0.7, color='steelblue', edgecolor='black')
        axes[0, 0].axvline(x=0.8, color='red', linestyle='--', alpha=0.7, label='High Quality Threshold')
        axes[0, 0].axvline(x=0.6, color='orange', linestyle='--', alpha=0.7, label='Medium Quality Threshold')
        axes[0, 0].set_xlabel('Quality Score')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Quality Scores')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 2. 质量分类饼图
        quality_categories = {
            'High (>0.8)': (scores > 0.8).sum(),
            'Medium (0.6-0.8)': ((scores >= 0.6) & (scores <= 0.8)).sum(),
            'Low (<0.6)': (scores < 0.6).sum()
        }

        colors = ['#2ecc71', '#f39c12', '#e74c3c']
        axes[0, 1].pie(quality_categories.values(), labels=quality_categories.keys(),
                       autopct='%1.1f%%', colors=colors, startangle=90)
        axes[0, 1].set_title('Quality Category Distribution')

        # 3. AP粘度 > TDL粘度检查
        ap_gt_tdl = data["AP_viscosity"] > data["TDL_viscosity"]
        violation_rate = 1 - ap_gt_tdl.mean()

        axes[0, 2].bar(['Valid', 'Violation'],
                       [ap_gt_tdl.sum(), len(data) - ap_gt_tdl.sum()],
                       color=['green', 'red'], alpha=0.7)
        axes[0, 2].set_ylabel('Count')
        axes[0, 2].set_title(f'AP > TDL Viscosity Check\nViolation Rate: {violation_rate:.2%}')
        axes[0, 2].grid(True, alpha=0.3, axis='y')

        # 4. 粘度比合理性检查
        viscosity_ratio = data["TDL_viscosity"] / data["AP_viscosity"]
        in_range = ((viscosity_ratio > 0.05) & (viscosity_ratio < 0.7)).mean()

        ax4 = axes[1, 0]
        ax4.hist(viscosity_ratio, bins=30, alpha=0.7, color='purple', edgecolor='black')
        ax4.axvline(x=0.05, color='red', linestyle='--', alpha=0.7, label='Lower Bound (0.05)')
        ax4.axvline(x=0.7, color='red', linestyle='--', alpha=0.7, label='Upper Bound (0.7)')
        ax4.axvline(x=0.25, color='green', linestyle='-', alpha=0.5, label='Ideal Range Center')
        ax4.set_xlabel('Viscosity Ratio (TDL/AP)')
        ax4.set_ylabel('Frequency')
        ax4.set_title(f'Viscosity Ratio Distribution\n{in_range:.2%} in valid range')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # 5. 温度-粘度相关性验证
        temperature = data["temperature"]
        ap_viscosity = data["AP_viscosity"]

        # 计算相关系数
        correlation = np.corrcoef(temperature, ap_viscosity)[0, 1]

        axes[1, 1].scatter(temperature, ap_viscosity, alpha=0.6, s=20)

        # 添加趋势线
        if len(temperature) > 1:
            z = np.polyfit(temperature, ap_viscosity, 1)
            p = np.poly1d(z)
            x_range = np.linspace(temperature.min(), temperature.max(), 100)
            axes[1, 1].plot(x_range, p(x_range), "r--", alpha=0.8,
                            label=f'Trend (corr={correlation:.3f})')

        axes[1, 1].set_xlabel('Temperature (°C)')
        axes[1, 1].set_ylabel('AP Viscosity (Pa·s)')
        axes[1, 1].set_title('Temperature vs AP Viscosity\n(Negative correlation expected)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        # 6. 参数范围合理性检查
        param_ranges = {
            'temperature': (20, 100),
            'rpm': (1, 50),
            'AP_viscosity': (5, 200),
            'TDL_viscosity': (0.5, 80)
        }

        out_of_range_counts = []
        param_names = []

        for param, (low, high) in param_ranges.items():
            if param in data.columns:
                out_of_range = ((data[param] < low) | (data[param] > high)).sum()
                out_of_range_counts.append(out_of_range / len(data) * 100)
                param_names.append(param)

        axes[1, 2].barh(param_names, out_of_range_counts, color='salmon', alpha=0.7)
        axes[1, 2].set_xlabel('Out of Range Percentage (%)')
        axes[1, 2].set_title('Parameter Range Violations')
        axes[1, 2].grid(True, alpha=0.3, axis='x')

        plt.suptitle('Physics Constraint Validation Report', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_distribution_difference_heatmap(real_data: pd.DataFrame, generated_data: pd.DataFrame):
        """
        二、分布差异热力图
        量化展示生成数据与真实数据在各特征分布上的差异
        """
        if real_data is None or len(real_data) == 0:
            print("No real data available for distribution comparison")
            return

        # 选择共同的特征列
        common_cols = [col for col in real_data.columns
                       if col in generated_data.columns
                       and real_data[col].dtype in ['float64', 'int64']]

        if len(common_cols) < 3:
            print(f"Insufficient common columns for comparison: {common_cols}")
            return

        # 计算多个分布距离指标
        from scipy import stats
        from scipy.spatial.distance import jensenshannon

        metrics = ['JS_Divergence', 'KS_Statistic', 'Mean_Diff_Pct', 'Std_Diff_Pct']
        distances = {metric: [] for metric in metrics}

        print("\n" + "=" * 60)
        print("Distribution Difference Analysis")
        print("=" * 60)

        for col in common_cols:
            real_vals = real_data[col].dropna().values
            gen_vals = generated_data[col].dropna().values

            if len(real_vals) < 10 or len(gen_vals) < 10:
                continue

            # 1. Jensen-Shannon散度
            # 创建直方图计算概率分布
            combined = np.concatenate([real_vals, gen_vals])
            bins = np.histogram_bin_edges(combined, bins='auto')

            p_real, _ = np.histogram(real_vals, bins=bins, density=True)
            p_gen, _ = np.histogram(gen_vals, bins=bins, density=True)

            # 添加小值避免零概率
            p_real = p_real + 1e-10
            p_gen = p_gen + 1e-10

            js_div = jensenshannon(p_real, p_gen)
            distances['JS_Divergence'].append(js_div)

            # 2. Kolmogorov-Smirnov统计量
            ks_stat, _ = stats.ks_2samp(real_vals, gen_vals)
            distances['KS_Statistic'].append(ks_stat)

            # 3. 均值差异百分比
            real_mean = np.mean(real_vals)
            gen_mean = np.mean(gen_vals)
            mean_diff_pct = abs(real_mean - gen_mean) / (abs(real_mean) + 1e-10) * 100
            distances['Mean_Diff_Pct'].append(mean_diff_pct)

            # 4. 标准差差异百分比
            real_std = np.std(real_vals)
            gen_std = np.std(gen_vals)
            std_diff_pct = abs(real_std - gen_std) / (real_std + 1e-10) * 100
            distances['Std_Diff_Pct'].append(std_diff_pct)

            print(
                f"{col:20s}: JS={js_div:.4f}, KS={ks_stat:.4f}, MeanDiff={mean_diff_pct:.1f}%, StdDiff={std_diff_pct:.1f}%")

        # 创建热力图
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        metrics_short = ['JS', 'KS', 'Mean%', 'Std%']
        feature_labels = common_cols[:len(distances['JS_Divergence'])]  # 只取有计算结果的列

        for idx, (metric, short_name) in enumerate(zip(metrics, metrics_short)):
            ax = axes[idx // 2, idx % 2]

            if len(distances[metric]) > 0:
                # 转换为颜色矩阵
                dist_array = np.array(distances[metric]).reshape(-1, 1)

                # 归一化（0-1）
                if metric.endswith('Pct'):
                    # 百分比指标，用log scale
                    dist_norm = np.log1p(dist_array) / np.log1p(np.max(dist_array))
                else:
                    dist_norm = dist_array / np.max(dist_array)

                # 绘制热力图
                im = ax.imshow(dist_norm, cmap='RdYlBu_r', aspect='auto', vmin=0, vmax=1)

                # 设置坐标轴
                ax.set_yticks(range(len(feature_labels)))
                ax.set_yticklabels(feature_labels, fontsize=9)
                ax.set_xticks([0])
                ax.set_xticklabels([short_name])

                # 添加数值
                for i, dist in enumerate(dist_array):
                    color = 'white' if dist_norm[i, 0] > 0.7 else 'black'
                    if metric.endswith('Pct'):
                        text = f'{dist[0]:.1f}%'
                    else:
                        text = f'{dist[0]:.3f}'
                    ax.text(0, i, text, ha='center', va='center',
                            color=color, fontsize=8, fontweight='bold')

                ax.set_title(f'{metric} Distribution Distance')
            else:
                ax.text(0.5, 0.5, f'No data for {metric}',
                        ha='center', va='center', fontsize=12)
                ax.set_title(f'{metric} Distribution Distance')

        plt.suptitle('Distribution Difference Heatmap: Real vs Generated Data\n'
                     '(Darker colors indicate larger differences)',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

        # 计算总体分布一致性分数
        if len(distances['JS_Divergence']) > 0:
            avg_js = np.mean(distances['JS_Divergence'])
            avg_ks = np.mean(distances['KS_Statistic'])
            consistency_score = 1.0 / (1.0 + avg_js + avg_ks)

            print("\n" + "=" * 60)
            print("Distribution Consistency Summary")
            print("=" * 60)
            print(f"Average JS Divergence: {avg_js:.4f}")
            print(f"Average KS Statistic: {avg_ks:.4f}")
            print(f"Distribution Consistency Score: {consistency_score:.3f} (1.0 = perfect)")

            if consistency_score > 0.9:
                print("✓ Excellent distribution consistency!")
            elif consistency_score > 0.7:
                print("✓ Good distribution consistency")
            elif consistency_score > 0.5:
                print("○ Moderate distribution consistency")
            else:
                print("✗ Poor distribution consistency - needs improvement")

    @staticmethod
    def plot_temporal_feature_heatmap(real_data: pd.DataFrame, generated_data: pd.DataFrame,
                                      time_col: str = "AP_time"):
        """
        三、时序特征热力图
        验证生成时序数据的时间维度特征是否与真实数据一致
        """
        if real_data is None or len(real_data) == 0:
            print("No real data available for temporal analysis")
            return

        if time_col not in real_data.columns or time_col not in generated_data.columns:
            print(f"Time column '{time_col}' not found in data")
            return

        # 检查是否有足够的时间序列数据
        if len(real_data) < 10 or len(generated_data) < 10:
            print("Insufficient data for temporal analysis")
            return

        # 选择数值型特征
        numeric_cols = ['temperature', 'rpm', 'AP_viscosity', 'TDL_viscosity',
                        'max_torque', 'volume_fraction']
        numeric_cols = [col for col in numeric_cols
                        if col in real_data.columns and col in generated_data.columns]

        if len(numeric_cols) < 2:
            print("Insufficient numeric columns for temporal analysis")
            return

        # 按时间排序
        real_sorted = real_data.sort_values(time_col).reset_index(drop=True)
        gen_sorted = generated_data.sort_values(time_col).reset_index(drop=True)

        # 计算滞后相关性
        max_lag = min(10, len(real_sorted) // 4, len(gen_sorted) // 4)

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        for idx, feature in enumerate(numeric_cols[:6]):  # 最多显示6个特征
            ax = axes[idx // 3, idx % 3]

            # 计算真实数据和生成数据的自相关函数
            real_acf = []
            gen_acf = []
            lags = list(range(max_lag))

            for lag in lags:
                if lag == 0:
                    # 滞后0的自相关是1
                    real_acf.append(1.0)
                    gen_acf.append(1.0)
                else:
                    # 计算滞后相关性
                    real_corr = np.corrcoef(real_sorted[feature].iloc[:-lag],
                                            real_sorted[feature].iloc[lag:])[0, 1]
                    gen_corr = np.corrcoef(gen_sorted[feature].iloc[:-lag],
                                           gen_sorted[feature].iloc[lag:])[0, 1]

                    real_acf.append(real_corr if not np.isnan(real_corr) else 0)
                    gen_acf.append(gen_corr if not np.isnan(gen_corr) else 0)

            # 计算相关系数矩阵
            corr_matrix = np.zeros((max_lag, max_lag))
            for i in range(max_lag):
                for j in range(max_lag):
                    # 这里我们使用滞后相关性的差异作为矩阵元素
                    if i == 0 or j == 0:
                        corr_matrix[i, j] = 0
                    else:
                        corr_matrix[i, j] = abs(real_acf[i] - real_acf[j]) - abs(gen_acf[i] - gen_acf[j])

            # 绘制热力图
            im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-0.5, vmax=0.5,
                           aspect='auto', interpolation='nearest')

            # 设置坐标轴
            ax.set_xticks(range(max_lag))
            ax.set_yticks(range(max_lag))
            ax.set_xticklabels([f'L{i}' for i in range(max_lag)], fontsize=8)
            ax.set_yticklabels([f'L{i}' for i in range(max_lag)], fontsize=8)

            # 添加颜色条
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            ax.set_title(f'{feature}: Lag Correlation Structure')

            # 添加文本描述
            real_trend = "decaying" if max(real_acf[1:]) < 0.5 else "persistent"
            gen_trend = "decaying" if max(gen_acf[1:]) < 0.5 else "persistent"
            consistency = "consistent" if real_trend == gen_trend else "inconsistent"

            ax.text(0.5, -0.15, f'Trend: Real={real_trend}, Gen={gen_trend} ({consistency})',
                    transform=ax.transAxes, ha='center', fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.5))

        plt.suptitle('Temporal Feature Heatmap: Lag Correlation Structure Comparison\n'
                     '(Red: Generated data has stronger correlation structure)\n'
                     '(Blue: Real data has stronger correlation structure)',
                     fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.show()

        # 计算时序一致性指标
        print("\n" + "=" * 60)
        print("Temporal Consistency Analysis")
        print("=" * 60)

        for feature in numeric_cols[:3]:  # 只显示前3个特征的详细分析
            # 计算一阶自相关性
            if len(real_sorted) > 1 and len(gen_sorted) > 1:
                real_autocorr = real_sorted[feature].autocorr(lag=1)
                gen_autocorr = gen_sorted[feature].autocorr(lag=1)

                if not np.isnan(real_autocorr) and not np.isnan(gen_autocorr):
                    autocorr_diff = abs(real_autocorr - gen_autocorr)

                    print(f"{feature:20s}: Real Autocorr(L1)={real_autocorr:.3f}, "
                          f"Gen Autocorr(L1)={gen_autocorr:.3f}, "
                          f"Diff={autocorr_diff:.3f}")

                    if autocorr_diff < 0.1:
                        print("  ✓ Good temporal consistency")
                    elif autocorr_diff < 0.2:
                        print("  ○ Moderate temporal consistency")
                    else:
                        print("  ✗ Poor temporal consistency")

        # 总体评估
        print("\nTemporal Pattern Assessment:")
        print("  Check if generated data preserves:")
        print("  1. Correlation decay patterns")
        print("  2. Periodicity (if present)")
        print("  3. Mean reversion characteristics")
        print("  4. Volatility clustering")

    # 其他方法保持不变...
    @staticmethod
    def plot_statistical_consistency(real_data: pd.DataFrame, generated_data: pd.DataFrame):
        """绘制统计一致性对比"""
        if real_data is None or len(real_data) == 0:
            print("No real data available for statistical comparison")
            return

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # 关键参数列表
        key_params = ['temperature', 'rpm', 'AP_viscosity', 'TDL_viscosity', 'R', 'volume_fraction']

        for idx, param in enumerate(key_params[:6]):  # 只显示前6个参数
            if param in real_data.columns and param in generated_data.columns:
                ax = axes[idx // 3, idx % 3]

                # 计算统计量
                real_mean = real_data[param].mean()
                real_std = real_data[param].std()
                gen_mean = generated_data[param].mean()
                gen_std = generated_data[param].std()

                # 绘制分布对比
                ax.hist(real_data[param].dropna(), bins=20, alpha=0.5,
                        label=f'Real (μ={real_mean:.2f}, σ={real_std:.2f})',
                        density=True, color='blue')
                ax.hist(generated_data[param].dropna(), bins=20, alpha=0.5,
                        label=f'Generated (μ={gen_mean:.2f}, σ={gen_std:.2f})',
                        density=True, color='orange')

                ax.set_xlabel(param.replace('_', ' ').title())
                ax.set_ylabel('Density')
                ax.set_title(f'{param.replace("_", " ").title()} Distribution Comparison')
                ax.legend()
                ax.grid(True, alpha=0.3)

        plt.suptitle('Statistical Consistency: Real vs Generated Data', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

        # 计算并显示统计差异
        print("\n" + "=" * 60)
        print("STATISTICAL CONSISTENCY ANALYSIS")
        print("=" * 60)

        for param in key_params:
            if param in real_data.columns and param in generated_data.columns:
                real_mean = real_data[param].mean()
                gen_mean = generated_data[param].mean()
                mean_diff = abs(real_mean - gen_mean) / real_mean * 100 if real_mean != 0 else 0

                real_std = real_data[param].std()
                gen_std = generated_data[param].std()
                std_diff = abs(real_std - gen_std) / real_std * 100 if real_std != 0 else 0

                print(f"{param:20s}: Mean diff = {mean_diff:5.1f}%, Std diff = {std_diff:5.1f}%")

    @staticmethod
    def plot_parameter_correlations(data: pd.DataFrame, title: str = "Generated Data"):
        """绘制参数间相关性热图"""
        # 选择关键参数
        correlation_params = ['temperature', 'rpm', 'max_torque', 'volume_fraction',
                              'AP_volume_fraction', 'R', 'AP_viscosity', 'TDL_viscosity']

        # 过滤存在的列
        available_params = [p for p in correlation_params if p in data.columns]

        if len(available_params) < 3:
            print(f"Insufficient parameters for correlation analysis: {available_params}")
            return
        if 'R' in data.columns and 'AP_viscosity' in data.columns:
            R_centered = data['R'] - data['R'].mean()
            beta = np.dot(data['AP_viscosity'], R_centered) / np.dot(R_centered, R_centered)
            data = data.copy()  # 避免修改原 DataFrame
            data['AP_viscosity'] = data['AP_viscosity'] - beta * R_centered
        # 计算相关系数矩阵
        corr_matrix = data[available_params].corr()

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 1. 相关系数热图
        im = axes[0].imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
        axes[0].set_xticks(range(len(available_params)))
        axes[0].set_yticks(range(len(available_params)))
        axes[0].set_xticklabels(available_params, rotation=45, ha='right')
        axes[0].set_yticklabels(available_params)
        axes[0].set_title(f'Parameter Correlation Heatmap\n{title}')

        # 添加相关系数值
        for i in range(len(available_params)):
            for j in range(len(available_params)):
                text = axes[0].text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                                    ha="center", va="center", color="black", fontsize=8)

        plt.colorbar(im, ax=axes[0])

        # 2. 关键物理关系验证
        key_relationships = [
            ('temperature', 'AP_viscosity', 'Temperature vs AP Viscosity', -1, 'Negative'),
            ('rpm', 'AP_viscosity', 'RPM vs AP Viscosity', -1, 'Negative'),
            ('R', 'TDL_viscosity', 'R vs TDL Viscosity', -1, 'Negative'),
            ('volume_fraction', 'AP_viscosity', 'Solid Content vs AP Viscosity', 1, 'Positive')
        ]

        relationship_data = []
        for param1, param2, rel_name, expected_sign, expected_dir in key_relationships:
            if param1 in data.columns and param2 in data.columns:
                corr = data[param1].corr(data[param2])
                relationship_data.append({
                    'Relationship': rel_name,
                    'Correlation': corr,
                    'Expected': expected_dir,
                    'Status': '✓' if (corr * expected_sign) > 0.3 else '✗'
                })

        if relationship_data:
            # 创建关系验证条形图
            df_relationships = pd.DataFrame(relationship_data)
            colors = ['green' if s == '✓' else 'red' for s in df_relationships['Status']]

            axes[1].barh(range(len(df_relationships)), df_relationships['Correlation'],
                         color=colors, alpha=0.7)
            axes[1].set_yticks(range(len(df_relationships)))
            axes[1].set_yticklabels(df_relationships['Relationship'])
            axes[1].set_xlabel('Correlation Coefficient')
            axes[1].set_title('Key Physical Relationships Validation')
            axes[1].axvline(x=0, color='black', linestyle='-', alpha=0.3)
            axes[1].grid(True, alpha=0.3, axis='x')

            # 添加相关系数值标签
            for i, (corr, status) in enumerate(zip(df_relationships['Correlation'], df_relationships['Status'])):
                axes[1].text(corr, i, f' {corr:.3f} {status}',
                             va='center', fontsize=9,
                             color='black' if abs(corr) < 0.7 else 'white')

        plt.suptitle(f'Parameter Correlation Analysis - {title}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_generation_diversity(data: pd.DataFrame, real_data: pd.DataFrame = None):
        """评估生成数据的多样性"""
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        from sklearn.preprocessing import StandardScaler
        param_physical_ranges = {
            "AP_time": (2.0, 30.0),
            "TDL_time": (10.0, 60.0),
            "rpm": (5.0, 25.0),
            "temperature": (35.0, 70.0),
            "max_torque": (500.0, 4000.0),
            "volume_fraction": (0.4, 0.8),
            "AP_volume_fraction": (0.6, 0.9),
            "R": (0.65, 1.10)
        }
        # 选择数值型参数
        numeric_params = ['AP_time', 'TDL_time', 'rpm', 'temperature', 'max_torque',
                          'volume_fraction', 'AP_volume_fraction', 'R',
                          'AP_viscosity', 'TDL_viscosity']

        available_params = [p for p in numeric_params if p in data.columns]

        if len(available_params) < 3:
            print("Insufficient parameters for diversity analysis")
            return

        # 准备数据
        X = data[available_params].values

        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 1. PCA降维可视化
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)

        scatter1 = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.6, s=20,
                                   c=data.get('质量评分', 0.5) if '质量评分' in data.columns else 'steelblue',
                                   cmap='viridis', edgecolors='k', linewidths=0.5)
        axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
        axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
        axes[0].set_title('PCA: Data Distribution in Latent Space')
        axes[0].grid(True, alpha=0.3)
        if '质量评分' in data.columns:
            plt.colorbar(scatter1, ax=axes[0], label='Quality Score')

        # 2. t-SNE可视化（如果数据量不大）
        if len(data) <= 1000:
            try:
                tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(data) - 1))
                X_tsne = tsne.fit_transform(X_scaled)

                scatter_color = data.get('质量评分', 0.5) if '质量评分' in data.columns else 'steelblue'
                cmap = 'viridis' if '质量评分' in data.columns else None

                scatter2 = axes[1].scatter(X_tsne[:, 0], X_tsne[:, 1], alpha=0.6, s=20,
                                           c=scatter_color, cmap=cmap,
                                           edgecolors='k', linewidths=0.5)
                axes[1].set_xlabel('t-SNE 1')
                axes[1].set_ylabel('t-SNE 2')
                axes[1].set_title('t-SNE: Local Structure Preservation')
                axes[1].grid(True, alpha=0.3)
                if '质量评分' in data.columns:
                    plt.colorbar(scatter2, ax=axes[1], label='Quality Score')
            except Exception as e:
                axes[1].text(0.5, 0.5, f't-SNE failed\nError: {str(e)[:50]}',
                             ha='center', va='center')
                axes[1].set_title('t-SNE Visualization')
        else:
            axes[1].text(0.5, 0.5, 't-SNE skipped\n(too many samples for t-SNE)',
                         ha='center', va='center')
            axes[1].set_title('t-SNE Visualization')

        # 3. 参数空间覆盖度
        if real_data is not None:
            # 计算生成数据覆盖真实数据的程度
            coverage_metrics = {}

            for param, (low, high) in param_physical_ranges.items():
                if param not in data.columns:
                    continue

                series = pd.to_numeric(data[param], errors="coerce").dropna()
                if series.empty:
                    coverage = 0.0
                else:
                    coverage = (series.max() - series.min()) / (high - low)
                    coverage = np.clip(coverage, 0.0, 1.0)

                coverage_metrics[param] = coverage * 100

            if coverage_metrics:
                params = list(coverage_metrics.keys())
                coverages = list(coverage_metrics.values())

                bars = axes[2].barh(params, coverages, color='lightcoral', alpha=0.7)
                axes[2].set_xlabel('Coverage of Real Data Range (%)')
                axes[2].set_title('Parameter Space Coverage')
                axes[2].set_xlim(0, 100)
                axes[2].axvline(x=70, color='red', linestyle='--', alpha=0.5, label='Good Coverage Threshold')
                axes[2].axvline(x=50, color='orange', linestyle='--', alpha=0.5, label='Minimum Threshold')
                axes[2].legend(fontsize=8)
                axes[2].grid(True, alpha=0.3, axis='x')

                # 添加百分比标签
                for bar, coverage in zip(bars, coverages):
                    axes[2].text(min(coverage + 1, 99), bar.get_y() + bar.get_height() / 2,
                                 f'{coverage:.0f}%', va='center', fontsize=8)
            else:
                axes[2].text(0.5, 0.5, 'No real data for coverage analysis',
                             ha='center', va='center')
                axes[2].set_title('Parameter Space Coverage')
        else:
            axes[2].text(0.5, 0.5, 'Real data required for coverage analysis',
                         ha='center', va='center')
            axes[2].set_title('Parameter Space Coverage')

        plt.suptitle('Data Diversity and Coverage Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

        # 计算并显示多样性指标
        print("\n" + "=" * 60)
        print("DIVERSITY METRICS")
        print("=" * 60)

        # 计算方差
        variances = data[available_params].var()
        print("Parameter Variances:")
        for param, var in variances.items():
            print(f"  {param:20s}: {var:10.4f}")

        # 计算平均距离（简单的多样性度量）
        try:
            from scipy.spatial.distance import pdist
            if len(data) <= 100:  # 避免计算量太大
                sample_size = min(100, len(data))
                distances = pdist(X_scaled[:sample_size])
                avg_distance = distances.mean()
                print(f"\nAverage pairwise distance (scaled, {sample_size} samples): {avg_distance:.4f}")
        except ImportError:
            print("\nSciPy not available for distance calculation")

    @staticmethod
    def plot_training_history(history: Dict):
        """绘制训练历史"""
        if not history or 'd_loss' not in history:
            print("No training history data")
            return

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # 判别器损失
        axes[0].plot(history['d_loss'])
        axes[0].set_title('Discriminator Loss')
        axes[0].set_xlabel('Iteration')
        axes[0].set_ylabel('Loss')
        axes[0].grid(True, alpha=0.3)

        # 生成器损失
        axes[1].plot(history['g_loss'])
        axes[1].set_title('Generator Loss')
        axes[1].set_xlabel('Iteration')
        axes[1].set_ylabel('Loss')
        axes[1].grid(True, alpha=0.3)

        # 物理损失
        axes[2].plot(history['physics_loss'])
        axes[2].set_title('Physics Constraint Loss')
        axes[2].set_xlabel('Iteration')
        axes[2].set_ylabel('Loss')
        axes[2].grid(True, alpha=0.3)

        plt.suptitle('GAN Training History', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()