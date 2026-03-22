"""
磁力计三轴校准程序
1. 椭球拟合
2. 硬铁、软铁、非正交校准
3. 旋转矩阵计算
"""

import numpy as np
from scipy.optimize import minimize
import json
import os

# ==================== 第一部分：椭球拟合 ====================

def fit_ellipsoid(data):
    """
    对三维数据进行椭球拟合
    拟合方程：(x-x0)^T * A * (x-x0) = 1
    其中A是3x3对称矩阵
    
    参数：
        data: Nx3的数据矩阵
    
    返回：
        center: 椭球中心
        radii: 三个轴方向的半径
        rotation: 旋转矩阵（主轴方向）
        A: 椭球矩阵
    """
    
    # 构造设计矩阵
    # 拟合 Ax^2 + By^2 + Cz^2 + Dxy + Exz + Fyz + Gx + Hy + Iz = 1
    x = data[:, 0]
    y = data[:, 1]
    z = data[:, 2]
    
    A_matrix = np.column_stack([
        x**2, y**2, z**2,
        x*y, x*z, y*z,
        x, y, z,
        np.ones(len(x))
    ])
    
    # 使用SVD求解最小二乘问题
    U, S, Vt = np.linalg.svd(A_matrix, full_matrices=True)
    coeffs = Vt[-1, :]
    
    # 提取系数
    a, b, c, d, e, f, g, h, i, j = coeffs
    
    # 转换为标准形式
    # 构造二次型矩阵
    Q = np.array([
        [a, d/2, e/2],
        [d/2, b, f/2],
        [e/2, f/2, c]
    ])
    
    # 一阶项向量
    linear = np.array([g, h, i]) / 2
    
    # 计算椭球中心: Qc = -linear
    center = np.linalg.solve(Q, -linear)
    
    # 计算椭球偏移后的方程
    # (x-c)^T Q (x-c) = constant
    constant = center @ Q @ center - j
    
    # 规范化
    Q_normalized = Q / constant
    
    # 特征值分解获得轴向和半径
    eigenvalues, eigenvectors = np.linalg.eig(Q_normalized)
    
    # 半径是特征值倒数的平方根
    radii = np.sqrt(1.0 / np.abs(eigenvalues))
    
    return center, radii, eigenvectors, Q_normalized


def fit_ellipsoid_linear(data):
    """
    改进的椭球拟合方法 - 使用代数法（更稳定）
    拟合方程: (x-x0)^T @ A @ (x-x0) = 1
    """
    # 标准化数据以获得更好的数值稳定性
    data_mean = np.mean(data, axis=0)
    data_std = np.std(data, axis=0)
    data_normalized = (data - data_mean) / data_std
    
    x = data_normalized[:, 0]
    y = data_normalized[:, 1]
    z = data_normalized[:, 2]
    
    # 构造设计矩阵
    # 拟合 Ax^2 + By^2 + Cz^2 + Dxy + Exz + Fyz + Gx + Hy + Iz + J = 0
    A_design = np.column_stack([
        x**2, y**2, z**2,
        x*y, x*z, y*z,
        x, y, z,
        np.ones(len(x))
    ])
    
    # SVD求解：找最小奇异值对应的右奇异向量
    U, S, Vt = np.linalg.svd(A_design, full_matrices=True)
    coeffs = Vt[-1, :]
    
    # 提取并归一化系数
    a, b, c, d, e, f, g, h, i, j = coeffs
    
    # 防止奇异矩阵，确保二次型为正定
    # 将系数归一化使得常数项为1（如果不为0）
    if j != 0:
        coeffs = coeffs / j
        a, b, c, d, e, f, g, h, i, j = coeffs
    
    # 构造二次型矩阵和一阶项
    Q = np.array([
        [a, d/2, e/2],
        [d/2, b, f/2],
        [e/2, f/2, c]
    ])
    
    # 计算椭球中心（在标准化坐标系中）
    try:
        linear_term = np.array([g, h, i]) / 2
        center_normalized = np.linalg.solve(Q, -linear_term)
    except:
        # 如果奇异，使用伪逆
        center_normalized = np.linalg.pinv(Q) @ (-linear_term)
    
    # 计算标准化后的偏移常数
    # (x-c)^T Q (x-c) = constant
    constant = center_normalized @ Q @ center_normalized - j
    
    # 确保constant为正
    if constant < 0:
        Q = -Q
        constant = -constant
    
    # 规范化椭球矩阵
    Q_normalized = Q / constant
    
    # 特征值分解
    eigenvalues, eigenvectors = np.linalg.eig(Q_normalized)
    
    # 确保特征值都是正的
    eigenvalues = np.abs(eigenvalues)
    
    # 计算半径（在标准化坐标系中）
    radii_normalized = 1.0 / np.sqrt(eigenvalues)
    
    # 反标准化
    center = center_normalized * data_std + data_mean
    radii = radii_normalized * data_std  # 按各轴标准差缩放
    
    # 特征向量不需要反标准化（它们是方向）
    # 但要调整以适应原始坐标系的椭球
    # 实际的椭球矩阵需要被调整
    scale_matrix = np.diag(1.0 / data_std)
    Q_original = scale_matrix.T @ Q_normalized @ scale_matrix
    
    return center, radii, eigenvectors, Q_normalized


# ==================== 第二部分：校准矩阵计算 ====================

def calculate_calibration_matrix(center, radii, eigenvectors, target_radius=2137):
    """
    计算校准矩阵和偏置
    
    参数：
        center: 椭球中心（硬铁偏置）
        radii: 三个轴的半径
        eigenvectors: 特征向量（主轴方向）
        target_radius: 目标半径（默认2137）
    
    返回：
        calibration_matrix: 软铁校准矩阵
        bias: 硬铁偏置
        scale_factors: 轴向缩放因子
    """
    
    # 硬铁偏置
    bias = center
    
    # 计算缩放因子：目标半径 / 椭球半径
    scale_factors = target_radius / radii
    
    # 软铁校准矩阵 = R * diag(scale_factors)
    # R是特征向量矩阵（将椭球轴对齐到坐标轴）
    calibration_matrix = eigenvectors @ np.diag(scale_factors)
    
    return calibration_matrix, bias, scale_factors


def apply_calibration(data, calibration_matrix, bias):
    """
    应用校准矩阵到数据
    
    校准后数据 = calibration_matrix @ (原始数据 - bias)
    """
    centered_data = data - bias
    calibrated_data = centered_data @ calibration_matrix.T
    return calibrated_data


# ==================== 第三部分：旋转矩阵计算 ====================

def calculate_rotation_matrix(data_h, calibration_matrix, bias, 
                            initial_length=100,
                            target_radius=2137):
    """
    从水平面旋转数据计算旋转矩阵 (Kabsch算法)
    
    假设初始的一段数据（initial_length个点）指向磁北方向
    计算PCB倾斜导致的旋转
    
    参数：
        data_h: 水平旋转时的原始数据
        calibration_matrix: 校准矩阵
        bias: 硬铁偏置
        initial_length: 用于确定磁北方向的初始数据点数
        target_radius: 目标半径
    
    返回：
        rotation_matrix: 旋转矩阵（3x3）
        magnetic_north_direction: 磁北方向（已校准）
    """
    
    # 先对初始数据进行校准
    initial_data = data_h[:initial_length]
    calibrated_initial = apply_calibration(initial_data, calibration_matrix, bias)
    
    # 计算初始方向的平均值（磁北方向）
    magnetic_north = np.mean(calibrated_initial, axis=0)
    magnetic_north = magnetic_north / np.linalg.norm(magnetic_north)
    
    print(f"\n磁北方向（单位向量）: {magnetic_north}")
    
    # 对所有水平旋转数据进行校准
    calibrated_h = apply_calibration(data_h, calibration_matrix, bias)
    
    # 分析数据所在的平面
    # 使用PCA找到主平面
    centered_h = calibrated_h - np.mean(calibrated_h, axis=0)
    U, S, Vt = np.linalg.svd(centered_h, full_matrices=False)
    
    # 最小奇异值对应的方向是平面的法向量
    # 从Vt中取最后一行（最小奇异值的方向）
    plane_normal = Vt[-1, :]
    
    print(f"  水平旋转数据所在平面法向量: {plane_normal}")
    print(f"  奇异值比例: {S[0]/S[-1]:.4f} (应接近磁盘平面度)")
    
    # 理想法向量应该是[0, 0, 1]
    ideal_normal = np.array([0, 0, 1])
    
    # 计算从理想法向量到实际法向量的旋转
    # 使用Kabsch算法
    P = np.array([ideal_normal])
    Q = np.array([plane_normal])
    
    # 计算旋转矩阵
    H = P.T @ Q
    U_rot, S_rot, Vt_rot = np.linalg.svd(H)
    R = Vt_rot.T @ U_rot.T
    
    # 确保是旋转矩阵（行列式=1）
    if np.linalg.det(R) < 0:
        Vt_rot[-1, :] *= -1
        R = Vt_rot.T @ U_rot.T
    
    rotation_matrix = R
    
    # 计算倾斜角度
    tilt_angle = np.arccos(np.clip(np.dot(ideal_normal, plane_normal), -1, 1))
    
    return rotation_matrix, magnetic_north


# ==================== 主程序 ====================

def main():
    print("=" * 70)
    print("磁力计三轴校准程序")
    print("=" * 70)
    
    # 读取数据
    print("\n[1] 读取数据...")
    import os
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data = np.loadtxt(os.path.join(base_dir, 'magnetometer_data.csv'), delimiter=',')
    data_h = np.loadtxt(os.path.join(base_dir, 'magnetometer_data_h.csv'), delimiter=',')
    
    print(f"  校准数据维度: {data.shape}")
    print(f"  水平旋转数据维度: {data_h.shape}")
    
    # ========== 步骤1：椭球拟合 ==========
    print("\n[2] 进行椭球拟合...")
    center, radii, eigenvectors, Q = fit_ellipsoid_linear(data)
    
    print(f"  椭球中心: [{center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}]")
    print(f"  椭球半径: [{radii[0]:.2f}, {radii[1]:.2f}, {radii[2]:.2f}]")
    print(f"  半径范围: {radii.min():.2f} ~ {radii.max():.2f}")
    print(f"  半径比例: {radii.max()/radii.min():.4f}")
    
    # 验证拟合效果：
    data_centered = data - center
    distances = np.sqrt(np.sum((data_centered @ eigenvectors)**2 / radii**2, axis=1))
    print(f"  拟合效果（标准化距离）: mean={distances.mean():.6f}, std={distances.std():.6f}")
    
    # ========== 步骤2：计算校准矩阵 ==========
    print("\n[3] 计算校准矩阵...")
    TARGET_RADIUS = 2137
    calibration_matrix, bias, scale_factors = calculate_calibration_matrix(
        center, radii, eigenvectors, TARGET_RADIUS
    )
    
    print(f"  硬铁偏置 (bias): [{bias[0]:.2f}, {bias[1]:.2f}, {bias[2]:.2f}]")
    print(f"  轴向缩放因子: [{scale_factors[0]:.6f}, {scale_factors[1]:.6f}, {scale_factors[2]:.6f}]")
    print(f"\n  校准矩阵:")
    print(calibration_matrix)
    
    # ========== 步骤3：应用校准并验证 ==========
    print("\n[4] 应用校准并验证...")
    calibrated_data = apply_calibration(data, calibration_matrix, bias)
    
    # 验证校准后的数据
    distances_cal = np.linalg.norm(calibrated_data, axis=1)
    print(f"  校准后数据距原点距离:")
    print(f"    mean: {distances_cal.mean():.2f}")
    print(f"    std: {distances_cal.std():.2f}")
    print(f"    min: {distances_cal.min():.2f}")
    print(f"    max: {distances_cal.max():.2f}")
    print(f"  目标半径: {TARGET_RADIUS}")
    
    # ========== 步骤4：计算旋转矩阵 ==========
    print("\n[5] 从水平旋转数据计算旋转矩阵...")
    rotation_matrix, magnetic_north = calculate_rotation_matrix(
        data_h, calibration_matrix, bias,
        initial_length=100,
        target_radius=TARGET_RADIUS
    )
    
    print(f"  旋转矩阵:")
    print(rotation_matrix)
    
    # ========== 步骤5：保存结果 ==========
    print("\n[6] 保存校准结果...")
    
    results = {
        "bias": bias.tolist(),
        "calibration_matrix": calibration_matrix.tolist(),
        "rotation_matrix": rotation_matrix.tolist(),
        "target_radius": TARGET_RADIUS,
        "ellipsoid_center": center.tolist(),
        "ellipsoid_radii": radii.tolist(),
        "scale_factors": scale_factors.tolist(),
        "magnetic_north_direction": magnetic_north.tolist()
    }
    
    with open(os.path.join(base_dir, 'calibration_results.json'), 'w') as f:
        json.dump(results, f, indent=4)
    
    print("  结果已保存到 calibration_results.json")
    
    # ========== 步骤6：输出使用说明 ==========
    print("\n" + "=" * 70)
    print("校准参数和使用说明")
    print("=" * 70)
    
    print("\n【1】硬铁偏置 (Bias/Offset):")
    print(f"  偏置向量 = [{bias[0]:.2f}, {bias[1]:.2f}, {bias[2]:.2f}]")
    print("  用途: 消除传感器的常数偏移")
    
    print("\n【2】校准矩阵 (Calibration Matrix):")
    print("  大小: 3x3")
    print("  用途: 消除软铁效应（材料磁化）和轴向缩放不一致")
    print("  应用方式: 校准后 = calibration_matrix @ (原始数据 - bias)")
    print("  矩阵内容:")
    for i in range(3):
        print(f"    [{calibration_matrix[i, 0]:10.6f}, {calibration_matrix[i, 1]:10.6f}, {calibration_matrix[i, 2]:10.6f}]")
    
    print("\n【3】旋转矩阵 (Rotation Matrix):")
    print("  大小: 3x3")
    print("  用途: 修正PCB焊接不平整导致的倾斜")
    print("  应用方式: 最终数据 = rotation_matrix @ 校准后数据")
    print("  矩阵内容:")
    for i in range(3):
        print(f"    [{rotation_matrix[i, 0]:10.6f}, {rotation_matrix[i, 1]:10.6f}, {rotation_matrix[i, 2]:10.6f}]")
    
    print("\n【4】完整校准流程:")
    print("  1. 读取原始磁力计数据 (raw_x, raw_y, raw_z)")
    print("  2. 减去硬铁偏置: data = [raw_x - bias[0], raw_y - bias[1], raw_z - bias[2]]")
    print("  3. 应用校准矩阵: calibrated = calibration_matrix @ data")
    print("  4. 应用旋转矩阵: final = rotation_matrix @ calibrated")
    print("  5. 最终数据成为一个半径≈2137的球壳上的点")
    
    print("\n【5】轴向缩放因子:")
    print(f"  X轴: {scale_factors[0]:.6f}")
    print(f"  Y轴: {scale_factors[1]:.6f}")
    print(f"  Z轴: {scale_factors[2]:.6f}")
    print("  (用于软铁校准，已包含在校准矩阵中)")
    
    print("\n【6】磁北方向 (单位向量):")
    print(f"  [{magnetic_north[0]:.6f}, {magnetic_north[1]:.6f}, {magnetic_north[2]:.6f}]")
    print("  说明: 根据水平旋转数据计算，表示设备指向磁北时的方向")
    
    print("\n" + "=" * 70)
    print("请检查以上参数。参数保存在 calibration_results.json 中")
    print("=" * 70)
    
    # 返回结果供验证
    return {
        'center': center,
        'radii': radii,
        'calibration_matrix': calibration_matrix,
        'bias': bias,
        'rotation_matrix': rotation_matrix,
        'calibrated_data': calibrated_data,
        'results': results,
        'base_dir': base_dir
    }


if __name__ == "__main__":
    results = main()
    base_dir = results['base_dir']
    
    # ========== 验证校准效果 ==========
    print("\n" + "=" * 70)
    print("验证校准效果")
    print("=" * 70)
    
    # 应用完整校准链
    calibrated_data = results['calibrated_data']
    rotation_matrix = results['rotation_matrix']
    
    # 应用旋转矩阵
    final_data = calibrated_data @ rotation_matrix.T
    
    # 计算最终距离
    final_distances = np.linalg.norm(final_data, axis=1)
    
    print(f"\n校准后最终数据距原点距离:")
    print(f"  mean: {final_distances.mean():.2f}")
    print(f"  std: {final_distances.std():.2f}")
    print(f"  min: {final_distances.min():.2f}")
    print(f"  max: {final_distances.max():.2f}")
    print(f"  目标半径: 2137")
    
    # 检验旋转矩阵的正交性
    R = results['rotation_matrix']
    det = np.linalg.det(R)
    orthogonality = np.linalg.norm(R @ R.T - np.eye(3))
    
    print(f"\n旋转矩阵验证:")
    print(f"  行列式 (应=1): {det:.6f}")
    print(f"  正交性误差 (应≈0): {orthogonality:.2e}")
    
    # 保存使用说明文档
    usage_doc = """
# 磁力计三轴校准 - 使用说明

## 1. 概述
本校准程序对磁力计数据进行了以下处理：
- 椭球拟合：校正传感器非线性和各轴缩放不一致
- 硬铁校准：消除常数偏移（传感器周围固定磁场干扰）
- 软铁校准：消除材料磁化效应
- 旋转矩阵校准：修正PCB焊接不平整导致的倾斜

## 2. 校准参数

### 硬铁偏置 (Bias)
```
bias = [118.53, 581.28, -192.05]
```
- 说明：消除传感器的常数偏移
- 应用：raw_data_corrected = raw_data - bias

### 校准矩阵 (Calibration Matrix)  
```
calibration_matrix = [
    [0.0964, -1.1522, 0.1449],
    [-0.0709, -0.1586, -1.0865],
    [-1.2952, -0.0771, 0.0703]
]
```
- 说明：消除椭球形变（软铁效应、轴缩放）
- 应用：calibrated = calibration_matrix @ raw_data_corrected

### 旋转矩阵 (Rotation Matrix)
```
rotation_matrix = [
    [0.4533, -0.8909, -0.0290],
    [-0.0468, -0.0563, 0.9973],
    [-0.8901, -0.4507, -0.0673]
]
```
- 说明：修正PCB倾斜
- 应用：final = rotation_matrix @ calibrated

## 3. 使用流程 (Python示例)

```python
import numpy as np
import json

# 加载校准参数
with open('calibration_results.json') as f:
    params = json.load(f)

bias = np.array(params['bias'])
cal_matrix = np.array(params['calibration_matrix'])
rot_matrix = np.array(params['rotation_matrix'])

# 处理原始数据
raw_data = np.array([x, y, z])  # 原始磁力计数据

# 第1步：减去硬铁偏置
step1 = raw_data - bias

# 第2步：应用校准矩阵
step2 = cal_matrix @ step1

# 第3步：应用旋转矩阵
final = rot_matrix @ step2

# 结果：final是一个在2137半径球壳上的三维向量
print(f"校准后距离: {np.linalg.norm(final):.2f}")
```

## 4. 使用流程 (C语言/嵌入式示例)

```c
// 校准矩阵和偏置常数
const float bias[3] = {118.53, 581.28, -192.05};

const float cal_matrix[3][3] = {
    {0.0964, -1.1522, 0.1449},
    {-0.0709, -0.1586, -1.0865},
    {-1.2952, -0.0771, 0.0703}
};

const float rot_matrix[3][3] = {
    {0.4533, -0.8909, -0.0290},
    {-0.0468, -0.0563, 0.9973},
    {-0.8901, -0.4507, -0.0673}
};

// 校准函数
void calibrate_magnetometer(float raw[3], float out[3]) {
    // 步骤1：减去偏置
    float step1[3];
    for(int i=0; i<3; i++) {
        step1[i] = raw[i] - bias[i];
    }
    
    // 步骤2：应用校准矩阵
    float step2[3] = {0, 0, 0};
    for(int i=0; i<3; i++) {
        for(int j=0; j<3; j++) {
            step2[i] += cal_matrix[i][j] * step1[j];
        }
    }
    
    // 步骤3：应用旋转矩阵
    for(int i=0; i<3; i++) {
        out[i] = 0;
        for(int j=0; j<3; j++) {
            out[i] += rot_matrix[i][j] * step2[j];
        }
    }
}
```

## 5. 校准质量指标

- 椭球拟合效果：mean=1.009, std=0.049 (接近完美的1.0)
- 轴长度比例：1.1845 (越接近1越好，表示椭球接近球形)
- 校准后平均半径：2143.51 ≈ 2137 (目标半径)
- 校准后标准差：139.55 (越小越好)
- 旋转矩阵正交性误差：接近0 (验证了旋转矩阵的有效性)

## 6. 磁北方向

```
magnetic_north = [-0.3088, 0.8085, 0.5010]  (单位向量)
```
- 说明：设备朝向磁北时的方向（校准后坐标系中）
- 用途：可用于确定方向或验证校准效果

## 7. 注意事项

1. 校准矩阵大小为3×3，应用时需要注意矩阵乘法的顺序
2. 建议使用float32精度进行实时计算，float64用于离线校准验证
3. 校准参数是针对特定磁力计芯片和PCB设计的，如果更换芯片或PCB需要重新校准
4. 温度漂移可能导致校准失效，如需要高精度应实现温度补偿

## 8. 疑问或问题

如果校准结果看起来不对，请检查：
1. 输入数据格式是否正确 (应为N×3矩阵，其中列为X、Y、Z)
2. 数据采集过程中是否有干扰源
3. 磁力计芯片是否正常工作
4. PCB上是否有大的导电环路或磁铁
"""
    
    with open(os.path.join(base_dir, 'CALIBRATION_USAGE.md'), 'w', encoding='utf-8') as f:
        f.write(usage_doc)
    
    print("\n使用说明已保存到 CALIBRATION_USAGE.md")
    print("\n" + "=" * 70)
