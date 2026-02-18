#!/usr/bin/env python3
"""
直接运行模块一：纯物理模型数据生成
"""

import sys
import os

# 添加模块路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(current_dir, 'module1_data_generation'))

# 导入模块一
from data_generator import EnhancedPhysicsModel, RealDataProcessor
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

print("=" * 80)
print("MODULE 1: PURE PHYSICS MODEL DATA GENERATION")
print("=" * 80)


def generate_physics_data():
    """生成纯物理模型数据"""

    # 创建物理模型
    physics_model = EnhancedPhysicsModel()

    # 获取用户输入
    print("\nPlease configure the generation:")
    try:
        n_samples = int(input("Number of samples (default 200): ") or "200")
    except:
        n_samples = 200

    include_extreme = input("Include extreme data? (y/n, default y): ").strip().lower() or "y"
    include_extreme = include_extreme != 'n'

    random_seed = input("Random seed (default 42): ").strip() or "42"
    try:
        random_seed = int(random_seed)
    except:
        random_seed = 42

    # 生成数据
    print(f"\nGenerating {n_samples} samples...")
    print(f"Include extreme data: {include_extreme}")
    print(f"Random seed: {random_seed}")

    data = physics_model.generate(
        n_samples=n_samples,
        include_extreme=include_extreme,
        random_seed=random_seed
    )

    return data, physics_model


def analyze_data(data):
    """分析数据"""
    print("\n" + "=" * 60)
    print("DATA ANALYSIS")
    print("=" * 60)

    print(f"\nTotal samples: {len(data)}")
    print(f"Columns: {list(data.columns)}")

    # 关键统计信息
    key_columns = {
        'temperature': 'Temperature (°C)',
        'rpm': 'RPM',
        'AP_viscosity': 'AP Viscosity (Pa·s)',
        'TDL_viscosity': 'TDL Viscosity (Pa·s)',
        'R': 'R Value',
        '粘度比(TDL/AP)': 'Viscosity Ratio'
    }

    for col, desc in key_columns.items():
        if col in data.columns:
            print(f"\n{desc}:")
            print(f"  Min: {data[col].min():.3f}")
            print(f"  Max: {data[col].max():.3f}")
            print(f"  Mean: {data[col].mean():.3f}")
            print(f"  Std: {data[col].std():.3f}")

    # 工艺类型分布
    if '工艺类型' in data.columns:
        print("\nProcess Type Distribution:")
        process_counts = data['工艺类型'].value_counts()
        for process, count in process_counts.items():
            percentage = count / len(data) * 100
            print(f"  {process}: {count} samples ({percentage:.1f}%)")

    # 数据类别分布
    if '数据类别' in data.columns:
        print("\nData Category Distribution:")
        category_counts = data['数据类别'].value_counts()
        for category, count in category_counts.items():
            percentage = count / len(data) * 100
            print(f"  {category}: {count} samples ({percentage:.1f}%)")


def visualize_data(data):
    """可视化数据"""
    print("\n" + "=" * 60)
    print("DATA VISUALIZATION")
    print("=" * 60)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 1. 温度分布
    if 'temperature' in data.columns:
        axes[0, 0].hist(data['temperature'], bins=20, alpha=0.7, color='steelblue', edgecolor='black')
        axes[0, 0].set_xlabel('Temperature (°C)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Temperature Distribution')
        axes[0, 0].grid(True, alpha=0.3)

    # 2. AP粘度分布
    if 'AP_viscosity' in data.columns:
        axes[0, 1].hist(data['AP_viscosity'], bins=20, alpha=0.7, color='green', edgecolor='black')
        axes[0, 1].set_xlabel('AP Viscosity (Pa·s)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('AP Viscosity Distribution')
        axes[0, 1].grid(True, alpha=0.3)

    # 3. 粘度比分布
    if '粘度比(TDL/AP)' in data.columns:
        axes[0, 2].hist(data['粘度比(TDL/AP)'], bins=20, alpha=0.7, color='purple', edgecolor='black')
        axes[0, 2].set_xlabel('Viscosity Ratio (TDL/AP)')
        axes[0, 2].set_ylabel('Frequency')
        axes[0, 2].set_title('Viscosity Ratio Distribution')
        axes[0, 2].grid(True, alpha=0.3)

    # 4. 温度 vs AP粘度
    if 'temperature' in data.columns and 'AP_viscosity' in data.columns:
        axes[1, 0].scatter(data['temperature'], data['AP_viscosity'], alpha=0.6, s=20)
        axes[1, 0].set_xlabel('Temperature (°C)')
        axes[1, 0].set_ylabel('AP Viscosity (Pa·s)')
        axes[1, 0].set_title('Temperature vs AP Viscosity')
        axes[1, 0].grid(True, alpha=0.3)

        # 添加趋势线
        if len(data) > 1:
            z = np.polyfit(data['temperature'], data['AP_viscosity'], 1)
            p = np.poly1d(z)
            x_range = np.linspace(data['temperature'].min(), data['temperature'].max(), 100)
            axes[1, 0].plot(x_range, p(x_range), "r--", alpha=0.8)

    # 5. R值 vs TDL粘度
    if 'R' in data.columns and 'TDL_viscosity' in data.columns:
        axes[1, 1].scatter(data['R'], data['TDL_viscosity'], alpha=0.6, s=20, color='orange')
        axes[1, 1].set_xlabel('R Value')
        axes[1, 1].set_ylabel('TDL Viscosity (Pa·s)')
        axes[1, 1].set_title('R Value vs TDL Viscosity')
        axes[1, 1].grid(True, alpha=0.3)

    # 6. 工艺类型分布（条形图）
    if '工艺类型' in data.columns:
        process_counts = data['工艺类型'].value_counts()
        axes[1, 2].bar(process_counts.index, process_counts.values, alpha=0.7)
        axes[1, 2].set_xlabel('Process Type')
        axes[1, 2].set_ylabel('Count')
        axes[1, 2].set_title('Process Type Distribution')
        axes[1, 2].tick_params(axis='x', rotation=45)
        axes[1, 2].grid(True, alpha=0.3, axis='y')

    plt.suptitle('Physics Model Generated Data Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def save_data(data, physics_model):
    """保存数据"""
    print("\n" + "=" * 60)
    print("SAVING DATA")
    print("=" * 60)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存CSV数据
    csv_filename = f"physics_model_data_{timestamp}.csv"
    data.to_csv(csv_filename, index=False, encoding='utf-8-sig')
    print(f"✓ Data saved to: {csv_filename}")

    # 保存统计报告
    report_filename = f"physics_model_report_{timestamp}.txt"
    with open(report_filename, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("PHYSICS MODEL DATA GENERATION REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Generation Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Samples: {len(data)}\n\n")

        f.write("Key Statistics:\n")
        f.write("-" * 40 + "\n")

        key_stats = [
            ('temperature', 'Temperature (°C)'),
            ('rpm', 'RPM'),
            ('AP_viscosity', 'AP Viscosity (Pa·s)'),
            ('TDL_viscosity', 'TDL Viscosity (Pa·s)'),
            ('R', 'R Value'),
            ('粘度比(TDL/AP)', 'Viscosity Ratio')
        ]

        for col, desc in key_stats:
            if col in data.columns:
                f.write(f"{desc}:\n")
                f.write(f"  Min: {data[col].min():.3f}\n")
                f.write(f"  Max: {data[col].max():.3f}\n")
                f.write(f"  Mean: {data[col].mean():.3f}\n")
                f.write(f"  Std: {data[col].std():.3f}\n\n")

    print(f"✓ Report saved to: {report_filename}")

    return csv_filename, report_filename


def main():
    """主函数"""
    try:
        # 1. 生成数据
        data, physics_model = generate_physics_data()

        # 2. 显示前5个样本
        print("\n" + "=" * 60)
        print("SAMPLE DATA (First 5 samples)")
        print("=" * 60)

        display_cols = ['序号', 'temperature', 'rpm', 'R', 'AP_viscosity',
                        'TDL_viscosity', '粘度比(TDL/AP)', '工艺类型']
        display_cols = [col for col in display_cols if col in data.columns]

        if display_cols:
            print(data[display_cols].head().to_string(index=False))

        # 3. 分析数据
        analyze_data(data)

        # 4. 保存数据
        csv_file, report_file = save_data(data, physics_model)

        # 5. 询问是否可视化
        show_plots = input("\nShow visualizations? (y/n, default y): ").strip().lower() or "y"
        if show_plots != 'n':
            visualize_data(data)

        print("\n" + "=" * 80)
        print("PROCESS COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"\nFiles created:")
        print(f"  1. Data file: {csv_file}")
        print(f"  2. Report file: {report_file}")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()