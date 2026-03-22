"""
磁力计三轴校准数据可视化程序
展示原始数据、椭球拟合、校准前后数据对比
"""

import numpy as np
import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
from matplotlib import cm

# ==================== 数据加载函数 ====================

def load_data():
    """加载所有数据"""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 加载原始数据
    data_raw = np.loadtxt(os.path.join(base_dir, 'magnetometer_data.csv'), delimiter=',')
    data_h_raw = np.loadtxt(os.path.join(base_dir, 'magnetometer_data_h.csv'), delimiter=',')
    
    # 加载校准参数
    with open(os.path.join(base_dir, 'calibration_results.json')) as f:
        calib_params = json.load(f)
    
    return data_raw, data_h_raw, calib_params, base_dir


def apply_calibration(data, calib_params):
    """应用校准参数"""
    bias = np.array(calib_params['bias'])
    cal_matrix = np.array(calib_params['calibration_matrix'])
    rot_matrix = np.array(calib_params['rotation_matrix'])
    
    # 三步校准
    step1 = data - bias
    step2 = step1 @ cal_matrix.T
    step3 = step2 @ rot_matrix.T
    
    return step1, step2, step3


# ==================== 可视化函数 ====================

def plot_raw_data(data_raw, data_h_raw):
    """绘制原始数据对比"""
    fig = plt.figure(figsize=(16, 7))
    
    # 随机方向数据
    ax1 = fig.add_subplot(121, projection='3d')
    scatter1 = ax1.scatter(data_raw[:, 0], data_raw[:, 1], data_raw[:, 2], 
                          c=np.linalg.norm(data_raw, axis=1), cmap='viridis', s=20, alpha=0.6)
    ax1.set_xlabel('X (raw)', fontsize=10)
    ax1.set_ylabel('Y (raw)', fontsize=10)
    ax1.set_zlabel('Z (raw)', fontsize=10)
    ax1.set_title('原始数据 - 随机方向采样\n(共1786个样本)', fontsize=12, fontweight='bold')
    cbar1 = plt.colorbar(scatter1, ax=ax1, pad=0.1, shrink=0.8)
    cbar1.set_label('距离原点')
    
    # 水平旋转数据
    ax2 = fig.add_subplot(122, projection='3d')
    scatter2 = ax2.scatter(data_h_raw[:, 0], data_h_raw[:, 1], data_h_raw[:, 2],
                          c=np.arange(len(data_h_raw)), cmap='plasma', s=20, alpha=0.6)
    ax2.set_xlabel('X (raw)', fontsize=10)
    ax2.set_ylabel('Y (raw)', fontsize=10)
    ax2.set_zlabel('Z (raw)', fontsize=10)
    ax2.set_title('原始数据 - 水平旋转采样\n(共1025个样本)', fontsize=12, fontweight='bold')
    cbar2 = plt.colorbar(scatter2, ax=ax2, pad=0.1, shrink=0.8)
    cbar2.set_label('采样时间序列')
    
    plt.tight_layout()
    return fig


def plot_ellipsoid_fitting(data_raw, calib_params):
    """绘制椭球拟合可视化"""
    fig = plt.figure(figsize=(16, 7))
    
    # 原始数据与椭球
    ax1 = fig.add_subplot(121, projection='3d')
    
    # 绘制原始数据
    distances = np.linalg.norm(data_raw, axis=1)
    scatter = ax1.scatter(data_raw[:, 0], data_raw[:, 1], data_raw[:, 2],
                         c=distances, cmap='viridis', s=20, alpha=0.5)
    
    # 绘制椭球中心
    center = np.array(calib_params['ellipsoid_center'])
    ax1.scatter(*center, color='red', s=200, marker='*', label='椭球中心', edgecolors='darkred', linewidth=2)
    
    # 绘制椭球框架（所有轴的三个方向）
    radii = np.array(calib_params['ellipsoid_radii'])
    eigenvectors = np.eye(3)  # 椭球已经对齐到坐标轴（近似）
    
    # 绘制椭球表面（参数方程）
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    x = radii[0] * np.outer(np.cos(u), np.sin(v)) + center[0]
    y = radii[1] * np.outer(np.sin(u), np.sin(v)) + center[1]
    z = radii[2] * np.outer(np.ones(np.size(u)), np.cos(v)) + center[2]
    
    ax1.plot_surface(x, y, z, alpha=0.2, color='cyan', edgecolor='none')
    
    ax1.set_xlabel('X', fontsize=10)
    ax1.set_ylabel('Y', fontsize=10)
    ax1.set_zlabel('Z', fontsize=10)
    ax1.set_title('原始数据与拟合椭球', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    cbar = plt.colorbar(scatter, ax=ax1, pad=0.1, shrink=0.8)
    cbar.set_label('距原点距离')
    
    # 椭球参数统计
    ax2 = fig.add_subplot(122)
    ax2.axis('off')
    
    stats_text = f"""
椭球拟合参数
━━━━━━━━━━━━━━━━━━━━━━━━

椭球中心：
  X: {center[0]:.2f}
  Y: {center[1]:.2f}
  Z: {center[2]:.2f}

椭球半径：
  长轴: {radii.max():.2f}
  中轴: {np.sort(radii)[1]:.2f}
  短轴: {radii.min():.2f}

半径比例：
  max/min = {radii.max()/radii.min():.4f}

原始数据统计：
  点数: {len(data_raw)}
  距离范围: {distances.min():.2f} ~ {distances.max():.2f}
  距离平均: {distances.mean():.2f}
  距离标差: {distances.std():.2f}

轴向缩放因子：
  X轴: {calib_params['scale_factors'][0]:.6f}
  Y轴: {calib_params['scale_factors'][1]:.6f}
  Z轴: {calib_params['scale_factors'][2]:.6f}
"""
    
    ax2.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
            verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    return fig


def plot_calibration_stages(data_raw, calib_params):
    """绘制校准过程的各个阶段"""
    fig = plt.figure(figsize=(18, 12))
    
    bias = np.array(calib_params['bias'])
    cal_matrix = np.array(calib_params['calibration_matrix'])
    rot_matrix = np.array(calib_params['rotation_matrix'])
    target_radius = calib_params['target_radius']
    
    # 第一步后的数据
    step1 = data_raw - bias
    dist1 = np.linalg.norm(step1, axis=1)
    
    # 第二步后的数据
    step2 = step1 @ cal_matrix.T
    dist2 = np.linalg.norm(step2, axis=1)
    
    # 第三步后的数据
    step3 = step2 @ rot_matrix.T
    dist3 = np.linalg.norm(step3, axis=1)
    
    # ========== 第0步：原始数据 ==========
    ax0 = fig.add_subplot(2, 3, 1, projection='3d')
    dist0 = np.linalg.norm(data_raw, axis=1)
    scatter0 = ax0.scatter(data_raw[:, 0], data_raw[:, 1], data_raw[:, 2],
                          c=dist0, cmap='viridis', s=10, alpha=0.6)
    ax0.set_xlabel('X', fontsize=9)
    ax0.set_ylabel('Y', fontsize=9)
    ax0.set_zlabel('Z', fontsize=9)
    ax0.set_title('第0步：原始数据\n(未校准)', fontsize=10, fontweight='bold')
    plt.colorbar(scatter0, ax=ax0, pad=0.1, shrink=0.7)
    
    # ========== 第1步：去硬铁偏置 ==========
    ax1 = fig.add_subplot(2, 3, 2, projection='3d')
    scatter1 = ax1.scatter(step1[:, 0], step1[:, 1], step1[:, 2],
                          c=dist1, cmap='viridis', s=10, alpha=0.6)
    ax1.set_xlabel('X', fontsize=9)
    ax1.set_ylabel('Y', fontsize=9)
    ax1.set_zlabel('Z', fontsize=9)
    ax1.set_title('第1步：去硬铁偏置\n(step1 = raw - bias)', fontsize=10, fontweight='bold')
    plt.colorbar(scatter1, ax=ax1, pad=0.1, shrink=0.7)
    
    # ========== 第2步：应用校准矩阵 ==========
    ax2 = fig.add_subplot(2, 3, 3, projection='3d')
    scatter2 = ax2.scatter(step2[:, 0], step2[:, 1], step2[:, 2],
                          c=dist2, cmap='viridis', s=10, alpha=0.6)
    ax2.set_xlabel('X', fontsize=9)
    ax2.set_ylabel('Y', fontsize=9)
    ax2.set_zlabel('Z', fontsize=9)
    ax2.set_title('第2步：软铁校准\n(step2 = cal_matrix @ step1)', fontsize=10, fontweight='bold')
    cbar2 = plt.colorbar(scatter2, ax=ax2, pad=0.1, shrink=0.7)
    cbar2.set_label('距离(应≈2137)')
    
    # ========== 第3步：应用旋转矩阵 ==========
    ax3 = fig.add_subplot(2, 3, 4, projection='3d')
    scatter3 = ax3.scatter(step3[:, 0], step3[:, 1], step3[:, 2],
                          c=dist3, cmap='viridis', s=10, alpha=0.6)
    ax3.set_xlabel('X', fontsize=9)
    ax3.set_ylabel('Y', fontsize=9)
    ax3.set_zlabel('Z', fontsize=9)
    ax3.set_title('第3步：旋转校准\n(step3 = rot_matrix @ step2)', fontsize=10, fontweight='bold')
    cbar3 = plt.colorbar(scatter3, ax=ax3, pad=0.1, shrink=0.7)
    cbar3.set_label(f'距离(目标{target_radius})')
    
    # ========== 距离分布对比 ==========
    ax4 = fig.add_subplot(2, 3, 5)
    ax4.hist(dist0, bins=50, alpha=0.5, label='原始', color='blue')
    ax4.hist(dist1, bins=50, alpha=0.5, label='去偏置', color='green')
    ax4.hist(dist2, bins=50, alpha=0.5, label='软铁校准', color='orange')
    ax4.hist(dist3, bins=50, alpha=0.5, label='旋转校准', color='red')
    ax4.axvline(target_radius, color='black', linestyle='--', linewidth=2, label=f'目标({target_radius})')
    ax4.set_xlabel('距离', fontsize=10)
    ax4.set_ylabel('频数', fontsize=10)
    ax4.set_title('各阶段距离分布', fontsize=10, fontweight='bold')
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    # ========== 校准质量统计表 ==========
    ax5 = fig.add_subplot(2, 3, 6)
    ax5.axis('off')
    
    stats_text = f"""
校准过程统计
━━━━━━━━━━━━━━━━━━━━━━━━━━

原始数据(step0):
  平均距离: {dist0.mean():.2f}
  标准差:   {dist0.std():.2f}
  范围:     {dist0.min():.2f}~{dist0.max():.2f}

去偏置后(step1):
  平均距离: {dist1.mean():.2f}
  标准差:   {dist1.std():.2f}

软铁校准(step2):
  平均距离: {dist2.mean():.2f}
  标准差:   {dist2.std():.2f}

最终校准(step3):
  平均距离: {dist3.mean():.2f}
  标准差:   {dist3.std():.2f}
  误差:     {abs(dist3.mean()-target_radius):.2f}({abs(dist3.mean()-target_radius)/target_radius*100:.2f}%)

目标半径: {target_radius}
"""
    
    ax5.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
            verticalalignment='center', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    plt.tight_layout()
    return fig


def plot_comparison_2d_projections(data_raw, calib_params):
    """绘制2D投影对比"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # 计算校准前后数据
    bias = np.array(calib_params['bias'])
    cal_matrix = np.array(calib_params['calibration_matrix'])
    rot_matrix = np.array(calib_params['rotation_matrix'])
    
    step1 = data_raw - bias
    step2 = step1 @ cal_matrix.T
    step3 = step2 @ rot_matrix.T
    
    target_radius = calib_params['target_radius']
    
    # ========== XY平面 ==========
    # 原始
    axes[0, 0].scatter(data_raw[:, 0], data_raw[:, 1], s=15, alpha=0.6, c='blue')
    axes[0, 0].set_xlabel('X', fontsize=10)
    axes[0, 0].set_ylabel('Y', fontsize=10)
    axes[0, 0].set_title('XY投影 - 原始数据', fontsize=11, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axis('equal')
    
    # 校准后
    axes[0, 1].scatter(step3[:, 0], step3[:, 1], s=15, alpha=0.6, c='red')
    circle = plt.Circle((0, 0), target_radius, fill=False, color='green', linewidth=2, linestyle='--', label='目标半径')
    axes[0, 1].add_patch(circle)
    axes[0, 1].set_xlabel('X', fontsize=10)
    axes[0, 1].set_ylabel('Y', fontsize=10)
    axes[0, 1].set_title('XY投影 - 校准后数据', fontsize=11, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axis('equal')
    axes[0, 1].legend(fontsize=9)
    
    # 距离分布
    dist_before = np.linalg.norm(data_raw, axis=1)
    dist_after = np.linalg.norm(step3, axis=1)
    axes[0, 2].hist(dist_before, bins=40, alpha=0.7, label='校准前', color='blue', edgecolor='black')
    axes[0, 2].hist(dist_after, bins=40, alpha=0.7, label='校准后', color='red', edgecolor='black')
    axes[0, 2].axvline(target_radius, color='green', linestyle='--', linewidth=2, label=f'目标({target_radius})')
    axes[0, 2].set_xlabel('距离', fontsize=10)
    axes[0, 2].set_ylabel('频数', fontsize=10)
    axes[0, 2].set_title('距离分布对比', fontsize=11, fontweight='bold')
    axes[0, 2].legend(fontsize=9)
    axes[0, 2].grid(True, alpha=0.3)
    
    # ========== XZ平面 ==========
    # 原始
    axes[1, 0].scatter(data_raw[:, 0], data_raw[:, 2], s=15, alpha=0.6, c='blue')
    axes[1, 0].set_xlabel('X', fontsize=10)
    axes[1, 0].set_ylabel('Z', fontsize=10)
    axes[1, 0].set_title('XZ投影 - 原始数据', fontsize=11, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axis('equal')
    
    # 校准后
    axes[1, 1].scatter(step3[:, 0], step3[:, 2], s=15, alpha=0.6, c='red')
    circle = plt.Circle((0, 0), target_radius, fill=False, color='green', linewidth=2, linestyle='--', label='目标半径')
    axes[1, 1].add_patch(circle)
    axes[1, 1].set_xlabel('X', fontsize=10)
    axes[1, 1].set_ylabel('Z', fontsize=10)
    axes[1, 1].set_title('XZ投影 - 校准后数据', fontsize=11, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axis('equal')
    axes[1, 1].legend(fontsize=9)
    
    # YZ平面
    axes[1, 2].scatter(step3[:, 1], step3[:, 2], s=15, alpha=0.6, c='red')
    circle = plt.Circle((0, 0), target_radius, fill=False, color='green', linewidth=2, linestyle='--', label='目标半径')
    axes[1, 2].add_patch(circle)
    axes[1, 2].set_xlabel('Y', fontsize=10)
    axes[1, 2].set_ylabel('Z', fontsize=10)
    axes[1, 2].set_title('YZ投影 - 校准后数据', fontsize=11, fontweight='bold')
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].axis('equal')
    axes[1, 2].legend(fontsize=9)
    
    plt.tight_layout()
    return fig


def plot_water_level_data_analysis(data_h_raw, calib_params):
    """水平旋转数据分析"""
    fig = plt.figure(figsize=(16, 12))
    
    bias = np.array(calib_params['bias'])
    cal_matrix = np.array(calib_params['calibration_matrix'])
    rot_matrix = np.array(calib_params['rotation_matrix'])
    
    # 校准水平旋转数据
    step1_h = data_h_raw - bias
    step2_h = step1_h @ cal_matrix.T
    step3_h = step2_h @ rot_matrix.T
    
    # ========== 3D原始水平数据 ==========
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    colors_h = np.arange(len(data_h_raw))
    scatter1 = ax1.scatter(data_h_raw[:, 0], data_h_raw[:, 1], data_h_raw[:, 2],
                          c=colors_h, cmap='hsv', s=20, alpha=0.8)
    ax1.set_xlabel('X', fontsize=9)
    ax1.set_ylabel('Y', fontsize=9)
    ax1.set_zlabel('Z', fontsize=9)
    ax1.set_title('水平旋转数据 - 原始', fontsize=10, fontweight='bold')
    cbar1 = plt.colorbar(scatter1, ax=ax1, pad=0.1, shrink=0.7)
    cbar1.set_label('采样序列')
    
    # ========== 3D校准后水平数据 ==========
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    dist3_h = np.linalg.norm(step3_h, axis=1)
    scatter2 = ax2.scatter(step3_h[:, 0], step3_h[:, 1], step3_h[:, 2],
                          c=colors_h, cmap='hsv', s=20, alpha=0.8)
    ax2.set_xlabel('X', fontsize=9)
    ax2.set_ylabel('Y', fontsize=9)
    ax2.set_zlabel('Z', fontsize=9)
    ax2.set_title('水平旋转数据 - 校准后\n(应形成圆形)', fontsize=10, fontweight='bold')
    
    # ========== XY平面（顶视图） ==========
    ax3 = fig.add_subplot(2, 3, 3)
    scatter3 = ax3.scatter(step3_h[:, 0], step3_h[:, 1], c=colors_h, cmap='hsv', s=30, alpha=0.8)
    # 添加参考圆
    target_radius = calib_params['target_radius']
    circle = plt.Circle((0, 0), target_radius, fill=False, color='black', linewidth=2, linestyle='--', label='目标半径')
    ax3.add_patch(circle)
    ax3.set_xlabel('X', fontsize=9)
    ax3.set_ylabel('Y', fontsize=9)
    ax3.set_title('水平视图 - XY平面', fontsize=10, fontweight='bold')
    ax3.axis('equal')
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8)
    
    # ========== 磁北方向指示 ==========
    ax4 = fig.add_subplot(2, 3, 4)
    mag_north = np.array(calib_params['magnetic_north_direction'])
    
    # 单位化显示
    step3_h_norm = step3_h / np.linalg.norm(step3_h, axis=1, keepdims=True)
    
    scatter4 = ax4.scatter(step3_h_norm[:, 0], step3_h_norm[:, 1], 
                          c=colors_h, cmap='hsv', s=30, alpha=0.8, label='单位向量')
    
    # 绘制磁北方向
    ax4.arrow(0, 0, mag_north[0]*0.8, mag_north[1]*0.8, head_width=0.1, head_length=0.1, 
             fc='red', ec='red', linewidth=3, label='磁北方向')
    
    # 绘制圆
    theta = np.linspace(0, 2*np.pi, 100)
    ax4.plot(np.cos(theta), np.sin(theta), 'k--', linewidth=1, alpha=0.5)
    
    ax4.set_xlabel('X (单位向量)', fontsize=9)
    ax4.set_ylabel('Y (单位向量)', fontsize=9)
    ax4.set_title('磁北方向识别', fontsize=10, fontweight='bold')
    ax4.set_xlim(-1.2, 1.2)
    ax4.set_ylim(-1.2, 1.2)
    ax4.axis('equal')
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8, loc='upper right')
    
    # ========== 距离和角度分析 ==========
    ax5 = fig.add_subplot(2, 3, 5)
    ax5_2 = ax5.twinx()
    
    angles = np.arctan2(step3_h[:, 1], step3_h[:, 0]) * 180 / np.pi
    angles = (angles + 180) % 360 - 180
    
    line1 = ax5.plot(range(len(dist3_h)), dist3_h, 'b-', alpha=0.7, linewidth=1, label='距离')
    ax5.set_ylabel('距离', color='b', fontsize=9)
    ax5.tick_params(axis='y', labelcolor='b')
    ax5.axhline(target_radius, color='g', linestyle='--', linewidth=2, alpha=0.7)
    
    line2 = ax5_2.plot(range(len(angles)), angles, 'r-', alpha=0.7, linewidth=1, label='角度')
    ax5_2.set_ylabel('旋转角度(度)', color='r', fontsize=9)
    ax5_2.tick_params(axis='y', labelcolor='r')
    
    ax5.set_xlabel('样本索引', fontsize=9)
    ax5.set_title('水平旋转序列分析', fontsize=10, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    # ========== 统计信息 ==========
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    
    stats_text = f"""
水平旋转数据统计
━━━━━━━━━━━━━━━━━━━━━━━━

采样点数: {len(data_h_raw)}

距离统计(校准后):
  平均值: {dist3_h.mean():.2f}
  标准差: {dist3_h.std():.2f}
  最小值: {dist3_h.min():.2f}
  最大值: {dist3_h.max():.2f}
  目标值: {target_radius}
  误差:   {abs(dist3_h.mean()-target_radius):.2f}

旋转角度统计:
  范围: {angles.min():.1f}° ~ {angles.max():.1f}°
  跨度: {angles.max()-angles.min():.1f}°

磁北方向(单位向量):
  X: {mag_north[0]:.4f}
  Y: {mag_north[1]:.4f}
  Z: {mag_north[2]:.4f}

前100个样本平均方向:
  指向磁北方位
"""
    
    ax6.text(0.1, 0.5, stats_text, fontsize=9, family='monospace',
            verticalalignment='center', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
    
    plt.tight_layout()
    return fig


# ==================== 主程序 ====================

def main():
    print("\n" + "="*70)
    print("磁力计数据可视化程序")
    print("="*70)
    
    # 加载数据
    print("\n[1] 加载数据...")
    data_raw, data_h_raw, calib_params, base_dir = load_data()
    print(f"  ✓ 加载完成")
    print(f"    - 随机方向数据: {data_raw.shape}")
    print(f"    - 水平旋转数据: {data_h_raw.shape}")
    
    # 创建可视化图表
    print("\n[2] 生成可视化图表...")
    
    # 图表1：原始数据对比
    print("  [2.1] 原始数据对比...")
    fig1 = plot_raw_data(data_raw, data_h_raw)
    
    # 图表2：椭球拟合
    print("  [2.2] 椭球拟合可视化...")
    fig2 = plot_ellipsoid_fitting(data_raw, calib_params)
    
    # 图表3：校准过程各阶段
    print("  [2.3] 校准过程详解...")
    fig3 = plot_calibration_stages(data_raw, calib_params)
    
    # 图表4：2D投影对比
    print("  [2.4] 2D投影对比...")
    fig4 = plot_comparison_2d_projections(data_raw, calib_params)
    
    # 图表5：水平旋转数据分析
    print("  [2.5] 水平旋转数据分析...")
    fig5 = plot_water_level_data_analysis(data_h_raw, calib_params)
    
    # 保存图表
    print("\n[3] 保存图表...")
    output_dir = os.path.join(base_dir, 'visualization')
    os.makedirs(output_dir, exist_ok=True)
    
    fig1.savefig(os.path.join(output_dir, '01_original_data_comparison.png'), dpi=150, bbox_inches='tight')
    print(f"  ✓ 01_original_data_comparison.png")
    
    fig2.savefig(os.path.join(output_dir, '02_ellipsoid_fitting.png'), dpi=150, bbox_inches='tight')
    print(f"  ✓ 02_ellipsoid_fitting.png")
    
    fig3.savefig(os.path.join(output_dir, '03_calibration_stages.png'), dpi=150, bbox_inches='tight')
    print(f"  ✓ 03_calibration_stages.png")
    
    fig4.savefig(os.path.join(output_dir, '04_2d_projection_comparison.png'), dpi=150, bbox_inches='tight')
    print(f"  ✓ 04_2d_projection_comparison.png")
    
    fig5.savefig(os.path.join(output_dir, '05_water_level_analysis.png'), dpi=150, bbox_inches='tight')
    print(f"  ✓ 05_water_level_analysis.png")
    
    # 显示图表
    print("\n[4] 显示图表...")
    print("  ♦ 按关闭窗口继续...")
    plt.show()
    
    print("\n" + "="*70)
    print("✓ 可视化完成！")
    print(f"✓ 所有图表已保存到: {output_dir}/")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
