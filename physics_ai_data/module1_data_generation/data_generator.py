"""
模块1：数据读取和纯物理机理数据生成
包含：增强物理模型、数据预处理、质量验证器
"""

import numpy as np
import pandas as pd
from scipy import stats
import warnings
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler
import pickle
from scipy.optimize import curve_fit

warnings.filterwarnings('ignore')


class EnhancedPhysicsModel:
    """增强的物理机理模型（支持真实数据校准）"""

    def __init__(self):
        self.process_table = self._initialize_process_table()
        self.scaler = StandardScaler()

        # 新增：可校准的物理参数
        self.Ea = 25000.0  # 活化能，可从真实数据校准
        self.T_ref = 323.15  # 参考温度
        self.phi_max = 0.92  # 最大堆积分数
        self.shear_params = {"lambda": 0.2, "m": 0.7, "eta_inf_ratio": 0.4}  # 剪切参数

    def _initialize_process_table(self):
        """初始化工艺类型表"""
        return {
            "extreme_high_temp": {
                "粘度基准值": 40.0,
                "温度范围": (63.0, 67.0),
                "扭矩范围": (2900.0, 4100.0),
                "rpm范围": (10.0, 20.0),
                "物理意义": "极端高温，分子运动剧烈，粘度最低",
                "适用材料": "热稳定性好的复合材料",
                "能量密度": "高",
                "粘度比范围": (0.15, 0.25)
            },
            "fast_mixing": {
                "粘度基准值": 48.0,
                "温度范围": (57.0, 63.0),
                "扭矩范围": (1800.0, 2600.0),
                "rpm范围": (15.0, 25.0),
                "物理意义": "快速混合，剪切稀化明显，破坏网络结构",
                "适用材料": "剪切敏感材料",
                "能量密度": "中高",
                "粘度比范围": (0.20, 0.30)
            },
            "high_torque": {
                "粘度基准值": 52.0,
                "温度范围": (56.0, 60.0),
                "扭矩范围": (2900.0, 4100.0),
                "rpm范围": (10.0, 20.0),
                "物理意义": "高能量输入，破坏粒子聚集，粘度较低",
                "适用材料": "高粘度体系",
                "能量密度": "高",
                "粘度比范围": (0.18, 0.28)
            },
            "standard": {
                "粘度基准值": 60.0,
                "温度范围": (51.0, 57.0),
                "扭矩范围": (1800.0, 2600.0),
                "rpm范围": (12.0, 18.0),
                "物理意义": "标准工艺条件，平衡能量输入与热效应",
                "适用材料": "通用复合材料",
                "能量密度": "中",
                "粘度比范围": (0.25, 0.35)
            },
            "slow_heating": {
                "粘度基准值": 68.0,
                "温度范围": (48.0, 52.0),
                "扭矩范围": (1300.0, 1900.0),
                "rpm范围": (8.0, 15.0),
                "物理意义": "缓慢加热，分子有序排列，粘度保留",
                "适用材料": "热敏感材料",
                "能量密度": "中低",
                "粘度比范围": (0.30, 0.40)
            },
            "low_energy": {
                "粘度基准值": 75.0,
                "温度范围": (46.0, 50.0),
                "扭矩范围": (1000.0, 1400.0),
                "rpm范围": (5.0, 12.0),
                "物理意义": "低能量输入，网络结构保持完整，粘度高",
                "适用材料": "凝胶体系",
                "能量密度": "低",
                "粘度比范围": (0.35, 0.45)
            },
            "cool_mixing": {
                "粘度基准值": 80.0,
                "温度范围": (42.0, 48.0),
                "扭矩范围": (1500.0, 2100.0),
                "rpm范围": (10.0, 20.0),
                "物理意义": "低温混合，分子间作用力强，粘度最高",
                "适用材料": "低温固化体系",
                "能量密度": "中",
                "粘度比范围": (0.40, 0.50)
            },
            "extreme_cool": {
                "粘度基准值": 95.0,
                "温度范围": (20.0, 35.0),
                "扭矩范围": (500.0, 1500.0),
                "rpm范围": (1.0, 10.0),
                "物理意义": "极端低温，分子运动受限，粘度极高",
                "适用材料": "特种低温材料",
                "能量密度": "低",
                "粘度比范围": (0.50, 0.70)
            },
            "ultra_high_temp": {
                "粘度基准值": 25.0,
                "温度范围": (75.0, 100.0),
                "扭矩范围": (4000.0, 10000.0),
                "rpm范围": (20.0, 50.0),
                "物理意义": "超高温，剧烈热运动，粘度极低",
                "适用材料": "高温稳定材料",
                "能量密度": "极高",
                "粘度比范围": (0.05, 0.15)
            }
        }

    def update_parameters(self, Ea: float = None, T_ref: float = None,
                          phi_max: float = None, shear_params: Dict = None):
        """更新物理参数（用于校准）"""
        if Ea is not None:
            self.Ea = Ea
        if T_ref is not None:
            self.T_ref = T_ref
        if phi_max is not None:
            self.phi_max = phi_max
        if shear_params is not None:
            self.shear_params.update(shear_params)

    def match_process_type(self, temperature: float, torque: float, rpm: float) -> Tuple[str, Dict]:
        """匹配工艺类型"""
        if temperature >= 75.0:
            return "ultra_high_temp", self.process_table["ultra_high_temp"]
        elif temperature <= 35.0:
            return "extreme_cool", self.process_table["extreme_cool"]

        scores = {}
        for process_name, params in self.process_table.items():
            if process_name in ["extreme_cool", "ultra_high_temp"]:
                continue

            temp_min, temp_max = params["温度范围"]
            torque_min, torque_max = params["扭矩范围"]
            rpm_min, rpm_max = params["rpm范围"]

            temp_center = (temp_min + temp_max) / 2.0
            temp_std = (temp_max - temp_min) / 4.0
            temp_score = np.exp(-0.5 * ((temperature - temp_center) / temp_std) ** 2)

            torque_center = (torque_min + torque_max) / 2.0
            torque_std = (torque_max - torque_min) / 4.0
            torque_score = np.exp(-0.5 * ((torque - torque_center) / torque_std) ** 2)

            rpm_center = (rpm_min + rpm_max) / 2.0
            rpm_std = (rpm_max - rpm_min) / 4.0
            rpm_score = np.exp(-0.5 * ((rpm - rpm_center) / rpm_std) ** 2)

            constraint_score = 1.0
            if "high_temp" in process_name and torque < 2000.0:
                constraint_score *= 0.7
            if "cool" in process_name and rpm > 20.0:
                constraint_score *= 0.7
            if "fast" in process_name and temperature < 50.0:
                constraint_score *= 0.8

            total_score = (0.4 * temp_score + 0.35 * torque_score + 0.25 * rpm_score) * constraint_score
            scores[process_name] = total_score

        matched_process = max(scores.items(), key=lambda x: x[1])[0]
        confidence = scores[matched_process]

        result_params = self.process_table[matched_process].copy()
        result_params["匹配置信度"] = round(float(confidence), 3)
        result_params["匹配质量"] = "高" if confidence > 0.8 else "中" if confidence > 0.6 else "低"

        return matched_process, result_params

    def calculate_peak_viscosity(self, base_viscosity: float, temperature: float, rpm: float,
                                 ap_time: float, ap_volume_fraction: float, volume_fraction: float,
                                 max_torque: float) -> float:
        R_gas = 8.314
        T_ref = self.T_ref
        T_current = max(temperature + 273.15, 1.0)

        # === 1. 温度（弱化权重，防止冲掉AP效应）===
        arrhenius = np.exp(self.Ea / R_gas * (1 / T_current - 1 / T_ref))
        arrhenius = np.clip(arrhenius, 0.5, 2.0)

        # === 2. AP固含量（核心增强项，强正相关）===
        ap_enhance = 1.0 + 2.8 * (ap_volume_fraction - 0.6)
        ap_enhance = np.clip(ap_enhance, 0.7, 2.2)

        # === 3. 总固含量（次要）===
        phi_max = self.phi_max
        vol_factor = (1 - volume_fraction / phi_max)
        vol_factor = np.clip(vol_factor, 0.2, 1.0)
        vol_factor = vol_factor ** (-1.2)

        # === 4. 剪切稀化 ===
        gamma = max(rpm, 0.1) * 5
        shear = self.shear_params["eta_inf_ratio"] + \
                (1 - self.shear_params["eta_inf_ratio"]) / (
                            1 + (self.shear_params["lambda"] * gamma) ** self.shear_params["m"])
        shear = np.clip(shear, 0.4, 1.0)

        # === 5. 时间增长（轻度）===
        time_factor = 1.0 + 0.12 * (1 - np.exp(-ap_time / 12.0))
        time_factor = np.clip(time_factor, 0.9, 1.25)

        # === 6. 扭矩 & R（微调）===
        torque_factor = 1.0 - 0.1 * np.log(max(max_torque, 1.0) / 2000.0)
        torque_factor = np.clip(torque_factor, 0.75, 1.15)

        r_factor = 0.95
        r_factor = np.clip(r_factor, 0.9, 1.1)

        # === 7. 综合 ===
        combined = (
                           0.55 +
                           0.15 * arrhenius +
                           0.15 * shear +
                           0.10 * time_factor +
                           0.05 * torque_factor
                   ) * r_factor
        phi_c = 0.62  # AP颗粒网络形成阈值
        network_boost = 1.0 + 3.0 / (1.0 + np.exp(-30 * (ap_volume_fraction - phi_c)))
        peak_viscosity = base_viscosity * combined * ap_enhance * network_boost

        peak_viscosity *= np.random.normal(1.0, 0.02)

        return round(float(np.clip(peak_viscosity, 8.0, 18000.0)), 1)

    def calculate_min_viscosity(self, base_viscosity: float, temperature: float, rpm: float,
                                tdl_time: float, r_value: float, volume_fraction: float,
                                max_torque: float, process_type: str) -> float:
        """计算最低粘度"""
        r_center = 0.9
        r_steepness = 15.0
        r_factor = 1.0 - 0.4 / (1.0 + np.exp(-r_steepness * (r_value - r_center)))
        r_factor = max(0.4, min(r_factor, 1.0))

        Ea_min = 35000.0
        R_gas = 8.314
        T_ref = self.T_ref
        T_current = max(temperature + 273.15, 1.0)

        if T_current > 0:
            arrhenius_factor = np.exp(Ea_min / R_gas * (1 / T_current - 1 / T_ref))
            arrhenius_factor = max(0.2, min(arrhenius_factor, 2.5))
        else:
            arrhenius_factor = 1.0

        gamma = max(rpm, 0.1) * 5.0
        lambda_min = self.shear_params["lambda"]
        m_min = self.shear_params["m"]
        eta_inf_ratio_min = self.shear_params["eta_inf_ratio"]

        if gamma > 0:
            shear_factor = eta_inf_ratio_min + (1.0 - eta_inf_ratio_min) / (1.0 + (lambda_min * gamma) ** m_min)
            shear_factor = max(0.2, min(shear_factor, 1.0))
        else:
            shear_factor = 1.0

        tau_cure = 30.0
        cure_steepness = 0.15

        if tdl_time > 0:
            cure_factor = 1.0 / (1.0 + np.exp(-cure_steepness * (tdl_time - tau_cure)))
            cure_factor = max(0.5, min(cure_factor, 1.2))
        else:
            cure_factor = 0.7

        process_factors = {
            "ultra_high_temp": 0.25,
            "extreme_high_temp": 0.4,
            "fast_mixing": 0.5,
            "high_torque": 0.45,
            "standard": 0.6,
            "slow_heating": 0.7,
            "low_energy": 0.75,
            "cool_mixing": 0.8,
            "extreme_cool": 1.0
        }

        process_factor = process_factors.get(process_type, 0.6)

        torque_ref = 2000.0
        if max_torque > 0:
            torque_factor = 1.0 - 0.15 * np.log(max(max_torque, 1.0) / torque_ref)
            torque_factor = max(0.6, min(torque_factor, 1.1))
        else:
            torque_factor = 1.0

        vol_factor = 1.0 + 0.05 * (volume_fraction - 0.6)
        vol_factor = max(0.9, min(vol_factor, 1.1))

        combined_factor = (
                r_factor * 0.35 +
                arrhenius_factor * 0.25 +
                shear_factor * 0.15 +
                cure_factor * 0.10 +
                process_factor * 0.08 +
                torque_factor * 0.05 +
                vol_factor * 0.02
        )

        min_viscosity = base_viscosity * 0.18 * combined_factor
        r_enhancement = 1.0 - 0.25 * (r_value - 0.8) / 0.2
        min_viscosity *= r_enhancement

        if min_viscosity > 0:
            measurement_error = np.random.normal(0, 0.015)
            min_viscosity *= (1.0 + measurement_error)

        min_viscosity = max(0.5, min(min_viscosity, 80.0))
        return round(float(min_viscosity), 1)

    def generate(self, n_samples: int = 200, include_extreme: bool = True,
                 random_seed: int = 42) -> pd.DataFrame:
        """生成数据"""
        np.random.seed(random_seed)
        data_list = []

        normal_ranges = {
            "AP_time": (2.0, 30.0),
            "TDL_time": (10.0, 60.0),
            "rpm": (5.0, 25.0),
            "temperature": (35.0, 70.0),
            "max_torque": (500.0, 4000.0),
            "volume_fraction": (0.4, 0.8),
            "AP_volume_fraction": (0.6, 0.9),
            "R": (0.65, 1.10)
        }

        if include_extreme:
            n_extreme = int(n_samples * 0.15)
            extreme_indices = np.random.choice(range(n_samples), n_extreme, replace=False)
        else:
            extreme_indices = []

        for i in range(n_samples):
            input_params = {}

            if i in extreme_indices:
                extreme_type = np.random.choice([
                    "ultra_high_temp", "extreme_cool", "high_R", "low_R",
                    "high_shear", "low_shear", "high_solid", "low_solid"
                ])

                if extreme_type == "ultra_high_temp":
                    input_params = {
                        "AP_time": float(np.random.uniform(2.0, 8.0)),
                        "TDL_time": float(np.random.uniform(12.0, 25.0)),
                        "rpm": float(np.random.uniform(25.0, 45.0)),
                        "temperature": float(np.random.uniform(75.0, 95.0)),
                        "max_torque": float(np.random.uniform(3000.0, 8000.0)),
                        "volume_fraction": float(np.random.uniform(0.25, 0.45)),
                        "AP_volume_fraction": float(np.random.uniform(0.35, 0.6)),
                        "R": float(np.random.uniform(0.95, 1.1))
                    }
                elif extreme_type == "extreme_cool":
                    input_params = {
                        "AP_time": float(np.random.uniform(20.0, 28.0)),
                        "TDL_time": float(np.random.uniform(40.0, 55.0)),
                        "rpm": float(np.random.uniform(2.0, 8.0)),
                        "temperature": float(np.random.uniform(22.0, 35.0)),
                        "max_torque": float(np.random.uniform(200.0, 800.0)),
                        "volume_fraction": float(np.random.uniform(0.75, 0.9)),
                        "AP_volume_fraction": float(np.random.uniform(0.85, 0.95)),
                        "R": float(np.random.uniform(0.65, 0.8))
                    }
                elif extreme_type == "high_R":
                    input_params = {
                        "R": float(np.random.uniform(1.0, 1.1)),
                        "temperature": float(np.random.uniform(60.0, 80.0)),
                        "rpm": float(np.random.uniform(15.0, 35.0)),
                        "max_torque": float(np.random.uniform(2000.0, 6000.0)),
                        "volume_fraction": float(np.random.uniform(0.35, 0.55)),
                        "AP_time": float(np.random.uniform(5.0, 12.0)),
                        "TDL_time": float(np.random.uniform(18.0, 30.0)),
                        "AP_volume_fraction": float(np.random.uniform(0.45, 0.65))
                    }
                elif extreme_type == "low_R":
                    input_params = {
                        "R": float(np.random.uniform(0.7, 0.8)),
                        "temperature": float(np.random.uniform(32.0, 48.0)),
                        "rpm": float(np.random.uniform(6.0, 18.0)),
                        "max_torque": float(np.random.uniform(400.0, 1200.0)),
                        "volume_fraction": float(np.random.uniform(0.65, 0.85)),
                        "AP_time": float(np.random.uniform(12.0, 22.0)),
                        "TDL_time": float(np.random.uniform(30.0, 45.0)),
                        "AP_volume_fraction": float(np.random.uniform(0.75, 0.9))
                    }
                else:
                    for param, (low, high) in normal_ranges.items():
                        if extreme_type == "high_shear" and param == "rpm":
                            input_params[param] = float(np.random.uniform(30.0, 45.0))
                        elif extreme_type == "low_shear" and param == "rpm":
                            input_params[param] = float(np.random.uniform(2.0, 10.0))
                        elif extreme_type == "high_solid" and param in ["volume_fraction", "AP_volume_fraction"]:
                            input_params[param] = float(np.random.uniform(0.8, 0.92))
                        elif extreme_type == "low_solid" and param in ["volume_fraction", "AP_volume_fraction"]:
                            input_params[param] = float(np.random.uniform(0.25, 0.4))
                        else:
                            input_params[param] = float(np.random.uniform(low, high))
            else:
                for param, (low, high) in normal_ranges.items():
                    input_params[param] = float(np.random.uniform(low, high))

            process_type, process_params = self.match_process_type(
                input_params["temperature"],
                input_params["max_torque"],
                input_params["rpm"]
            )

            base_viscosity = float(process_params["粘度基准值"])

            ap_viscosity = self.calculate_peak_viscosity(
                base_viscosity=base_viscosity,
                temperature=input_params["temperature"],
                rpm=input_params["rpm"],
                ap_time=input_params["AP_time"],
                ap_volume_fraction=input_params["AP_volume_fraction"],
                volume_fraction=input_params["volume_fraction"],
                max_torque=input_params["max_torque"],
            )

            tdl_viscosity = self.calculate_min_viscosity(
                base_viscosity=base_viscosity,
                temperature=input_params["temperature"],
                rpm=input_params["rpm"],
                tdl_time=input_params["TDL_time"],
                r_value=input_params["R"],
                volume_fraction=input_params["volume_fraction"],
                max_torque=input_params["max_torque"],
                process_type=process_type
            )

            viscosity_ratio = tdl_viscosity / ap_viscosity if ap_viscosity > 0 else 0.3
            target_ratio = np.random.uniform(0.22, 0.38)
            tdl_viscosity = 0.6 * tdl_viscosity + 0.4 * ap_viscosity * target_ratio
            viscosity_ratio = tdl_viscosity / ap_viscosity

            data = {
                "序号": i + 1,
                "AP_time": round(float(input_params["AP_time"]), 1),
                "TDL_time": round(float(input_params["TDL_time"]), 1),
                "rpm": int(input_params["rpm"]),
                "temperature": round(float(input_params["temperature"]), 1),
                "max_torque": round(float(input_params["max_torque"]), 1),
                "volume_fraction": round(float(input_params["volume_fraction"]), 3),
                "AP_volume_fraction": round(float(input_params["AP_volume_fraction"]), 3),
                "R": round(float(input_params["R"]), 3),
                "工艺类型": process_type,
                "AP_viscosity": float(ap_viscosity),
                "TDL_viscosity": float(tdl_viscosity),
                "粘度比(TDL/AP)": round(float(viscosity_ratio), 3),
                "数据类别": "极端" if i in extreme_indices else "正常"
            }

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

        try:
            df["温度范围"] = pd.cut(df["temperature"].astype(float),
                                    bins=[0.0, 35.0, 45.0, 55.0, 65.0, 75.0, 100.0],
                                    labels=["超低温", "低温", "中温", "中高温", "高温", "超高温"])
        except:
            pass

        # 强制转换关键覆盖度参数为 float（防止 dtype=object）
        for col in ["R", "AP_time", "TDL_time"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        print(
            "[CHECK]",
            "R:", df["R"].min(), df["R"].max(),
            "AP_time:", df["AP_time"].min(), df["AP_time"].max(),
            "TDL_time:", df["TDL_time"].min(), df["TDL_time"].max()
        )

        return df


class RealDataProcessor:
    """真实数据处理类"""

    @staticmethod
    def load_real_data(file_path: str) -> pd.DataFrame:
        """加载真实数据"""
        print(f"加载真实数据从: {file_path}")

        try:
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

    @staticmethod
    def preprocess_real_data(real_data: pd.DataFrame) -> pd.DataFrame:
        """预处理真实数据"""
        print("预处理真实数据...")

        column_mapping = {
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

        data = real_data.copy()

        # 重命名列
        renamed_count = 0
        for old_name, new_name in column_mapping.items():
            if old_name in data.columns and new_name not in data.columns:
                data = data.rename(columns={old_name: new_name})
                renamed_count += 1

        if renamed_count > 0:
            print(f"重命名了 {renamed_count} 个列")

        # 必需列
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

            for col in missing_columns:
                if col in ["AP_viscosity", "TDL_viscosity"]:
                    if col == "AP_viscosity" and "TDL_viscosity" in data.columns:
                        data[col] = data["TDL_viscosity"] / np.random.uniform(0.2, 0.4, len(data))
                        print(f"  已估算{col}（基于TDL粘度）")
                    elif col == "TDL_viscosity" and "AP_viscosity" in data.columns:
                        data[col] = data["AP_viscosity"] * np.random.uniform(0.2, 0.4, len(data))
                        print(f"  已估算{col}（基于AP粘度）")
                    else:
                        data[col] = 30.0 if col == "AP_viscosity" else 10.0
                        print(f"  已设置{col}的默认值")
                else:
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

        # 数据清洗
        initial_count = len(data)
        print(f"初始数据量: {initial_count}")

        data = data.replace([np.inf, -np.inf], np.nan)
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

        print(f"数据清洗完成: {initial_count} -> {len(data)} 条有效数据")

        return data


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
        if n_samples > 1:
            temp_mean = data["temperature"].mean()
            ap_mean = data["AP_viscosity"].mean()

            for i in range(n_samples):
                temp_diff = data.iloc[i]["temperature"] - temp_mean
                ap_diff = data.iloc[i]["AP_viscosity"] - ap_mean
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


# module1_data_generation/__init__.py
__all__ = ['EnhancedPhysicsModel', 'RealDataProcessor', 'DataQualityValidator']