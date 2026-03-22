import csv
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
import json
from pathlib import Path

plt.rcParams['font.sans-serif'] = [
    'Noto Sans CJK SC',  # 首选简体
    'Noto Sans CJK JP',
    'Noto Serif CJK JP',
    'DejaVu Sans'
]
plt.rcParams['axes.unicode_minus'] = False

class MagnetometerAxisCorrection:
    """
    磁力计Z轴倾斜校准类
    基于水平旋转数据计算线性变换矩阵，纠正由于芯片焊接倾斜导致的Z轴偏离垂直的问题
    """

    def __init__(self, csv_file):
        """初始化并读取CSV数据"""
        self.csv_file = csv_file
        self.raw_data = None
        self.center = None
        self.rotation_matrix = None #用于保存Z轴倾斜校准后得到的旋转矩阵
        self.total_calibration_matrix = None #用于保存总校准矩阵（倾斜校正 + 绕Z轴旋转方向校正）
        self.corrected_data = None
        self.load_data()

    def load_data(self):
        """从CSV文件加载数据"""
        data = []
        with open(self.csv_file, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                try:
                    x = float(row[0])
                    y = float(row[1])
                    z = float(row[2])
                    data.append([x, y, z])
                except (ValueError, IndexError):
                    continue
        self.raw_data = np.array(data)
        print(f"✓ 已加载 {len(self.raw_data)} 个数据点")

    def print_statistics(self):
        """打印数据统计信息"""
        print("\n" + "="*60)
        print("原始数据统计")
        print("="*60)
        
        for axis, name in enumerate(['X', 'Y', 'Z']):
            col_data = self.raw_data[:, axis]
            print(f"{name}轴:")
            print(f"  最小值: {np.min(col_data):>10.2f} μT")
            print(f"  最大值: {np.max(col_data):>10.2f} μT")
            print(f"  均值:   {np.mean(col_data):>10.2f} μT")
            print(f"  标准差: {np.std(col_data):>10.2f} μT")
            print(f"  极差:   {np.max(col_data) - np.min(col_data):>10.2f} μT")

        # 计算XY平面上的半径（距离中心的距离）
        center_xy = np.mean(self.raw_data[:, :2], axis=0)
        radii = np.sqrt((self.raw_data[:, 0] - center_xy[0])**2 + 
                        (self.raw_data[:, 1] - center_xy[1])**2)
        
        print(f"\nXY平面半径统计:")
        print(f"  最小值: {np.min(radii):>10.2f} μT")
        print(f"  最大值: {np.max(radii):>10.2f} μT")
        print(f"  均值:   {np.mean(radii):>10.2f} μT")
        print(f"  标准差: {np.std(radii):>10.2f} μT")

        print("="*60 + "\n")

    def Rodrigues_rotation_axis_angle_matrix(self, axis, angle):
        """
        计算绕任意轴旋转的旋转矩阵
        --------
        已知轴-角计算旋转矩阵：给定一个旋转轴（单位向量）和一个旋转角度，计算绕该轴旋转的旋转矩阵
        参数：
            axis - 旋转轴方向的向量
            angle - 绕着旋转轴旋转的角度;只接受弧度作为输入
        """
        axis = axis / np.linalg.norm(axis)#确保旋转轴是单位向量n
        K = np.array([[0, -axis[2], axis[1]],#[n]x ：反对称矩阵
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.dot(K, K)#只接受弧度作为输入
        return R
    
    def Rodrigues_rotation_sv2ev_matrix(self, u, v):
        '''
        计算从u向量所指方向旋转到v向量所指方向的旋转矩阵
        --------
        已知初始向量u和目的向量v计算旋转矩阵: 从u所指的方向旋转到v所指的方向满足v=Ru,可由u和v求出一个路径最短的旋转矩阵R
        参数：
            u - 初始向量，从该向量所指方向出发
            v - 目的向量，u最终旋转到v所指向的方向
        返回：
            R - u指的方向转到v指的方向的3*3旋转矩阵
        '''
        u_norm = np.linalg.norm(u)
        v_norm = np.linalg.norm(v)
        if u_norm < 1e-6 or v_norm < 1e-6:
            raise ValueError("输入向量必须是非零向量")
        
        u_Unit_vector = u / u_norm
        v_Unit_vector = v / v_norm

        c = u_Unit_vector @ v_Unit_vector          #单位u和单位v点积，c是常数
        t = np.cross(u_Unit_vector,v_Unit_vector)  #单位u和单位v叉乘，t是行向量
        s = np.linalg.norm(t)                      #向量t的范数，s是常数

        #处理特殊情况：当u和v平行或反平行时，s接近0，c接近1或-1，此时需要特殊处理
        if s < 1e-6:
            if c > 0:
                return np.eye(3)  # u和v已经在同一方向，无需旋转
            else:
                # u和v反向，选择一个垂直于u的任意轴进行180度旋转
                orthogonal_axis = np.array([1, 0, 0]) if abs(u_Unit_vector[0]) < 0.9 else np.array([0, 1, 0])  #任意找一个不与 u 平行的向量，以便后续叉乘求垂直轴。[1,0,0] 和 [0,1,0] 两个轴不可能同时与 u 平行，所以这两个候选里至少有一个能安全叉乘，这句话就是在挑那个安全的。
                rotation_axis   = np.cross(u_Unit_vector, orthogonal_axis)                                     #叉乘求垂直轴，当作旋转轴向量
                rotation_axis   /= np.linalg.norm(rotation_axis)                                               #单位化旋转轴向量
                return          self.Rodrigues_rotation_axis_angle_matrix(rotation_axis, np.pi)#轴-角公式                #采用绕垂直轴旋转180度的方式实现u和v反向的情况，轴-角计算旋转矩阵
            
        t_Cross_product_matrix = np.array([#t的叉乘矩阵，结果是3*3矩阵
            [0    ,-t[2],t[1] ],
            [t[2] ,0    ,-t[0]],
            [-t[1],t[0] ,0    ]
        ])
        
        R = (t_Cross_product_matrix @ t_Cross_product_matrix) * (1-c)/s**2 \
            + np.eye(3) \
            + t_Cross_product_matrix #Rodrigues旋转公式的矩阵形式的单位向量版本
        return R
    
    def calculate_Z_Axis_Inclination_matrix(self, Objective_direction=np.array([0, 0, -1])):
        """
        计算Z轴倾斜校准矩阵
        --------
        Objective_direction: 目的轴方向上的向量；规定了将拟合平面的向外法向量最终转到Objective_direction所指的方向上；默认是[0,0,-1]，即将拟合平面的向外法向量转到Z轴负方向上；

        原理：
        1. PCB在水平面上旋转一圈，数据应该形成一个圆形
        2. Z轴倾斜会导致旋转过程中Z值变化
        3. 拟合一个平面到所有数据点，计算该平面的法向量
        4. 计算从当前Z轴到正确垂直方向Z轴(Z轴输出数值恒定不变的位置)的旋转矩阵
        """
        print("\n" + "="*60)
        print("\n开始计算Z轴倾斜校准矩阵...")
        print("="*60)

        data = self.raw_data.copy()

        # 步骤1：计算数据中心
        self.center = np.mean(data, axis=0)
        print(f"  数据中心: [{self.center[0]:.2f}, {self.center[1]:.2f}, {self.center[2]:.2f}]")

        # 步骤2：中心化数据（去除平移）
        centered_data = data - self.center

        # 步骤3：使用SVD进行主成分分析 - 找到最佳拟合平面
        U, S, Vt = np.linalg.svd(centered_data, full_matrices=False) # 旋转一圈的数据应该主要分布在一个平面内  
        # Vt的最后一行对应最小奇异值，即垂直于数据分布平面的方向
        true_vertical = Vt[-1, :]                                      # 平面的法向量，方向不确定；
        # true_vertical = true_vertical / np.linalg.norm(true_vertical)  #(不强制转成单位向量，因为Rodrigues_rotation_sv2ev_matrix函数内部会处理)平面法向单位向量

        #步骤4：确保使true_vertical的方向始终是从原点穿过拟合平面向外;并且处理平面质心处于原点时，强制true_vertical的z分量为正（即指向z轴正方向）的情况；
        center_norm = np.linalg.norm(self.center)
        if center_norm > 1e-6:#数据平面质心不在原点上
            if np.dot(true_vertical, self.center) < 0:#如果true_vertical指向质心的反方向（即穿过拟合平面指向质心），就取反使其指向质心的方向（即穿过拟合平面指向外部）
                true_vertical = -true_vertical
        else :#数据平面质心几乎或就在原点上；强制将平面法向量true_vertical指向Z轴正方向
            if(true_vertical[2]<0):#质心在原点，无法通过质心位置判断true_vertical的方向；但根据我的数据，true_vertical的z分量是负的，所以我规定如果z分量是负的，就取反使其z分量变正（即指向z轴正方向）
                true_vertical = -true_vertical
         
        print(f"\n  数据分布分析:")
        print(f"    奇异值: {S}")
        print(f"    最小奇异值对应方向（真正的垂直方向）: [{true_vertical[0]:.6f}, {true_vertical[1]:.6f}, {true_vertical[2]:.6f}]")

        # 步骤5：已知拟合平面的法向单位量true_vertical，想将其旋转到任意目的向量Objective_direction所指的方向上；求出true_vertical到Objective_direction的旋转矩阵；
        self.rotation_matrix = self.Rodrigues_rotation_sv2ev_matrix(true_vertical, Objective_direction)#带入罗德里格斯公式，计算从true_vertical指的方向转到Objective_direction指的方向的旋转矩阵
        print(f"\n  计算得到的旋转矩阵:")
        for i in range(3):
            print(f"    [{self.rotation_matrix[i, 0]:>8.6f}, {self.rotation_matrix[i, 1]:>8.6f}, {self.rotation_matrix[i, 2]:>8.6f}]")

        # 步骤6：验证旋转矩阵是否正交
        is_orthogonal = np.allclose(np.dot(self.rotation_matrix, self.rotation_matrix.T), np.eye(3))
        det = np.linalg.det(self.rotation_matrix)
        print(f"\n  矩阵验证:")
        print(f"    是否正交: {is_orthogonal}")
        print(f"    行列式: {det:.6f}")

        # 步骤7：提取旋转角度
        rotation = R.from_matrix(self.rotation_matrix)
        euler_angles = rotation.as_euler('xyz', degrees=True)
        print(f"\n  欧拉角 (度): [{euler_angles[0]:.2f}, {euler_angles[1]:.2f}, {euler_angles[2]:.2f}]")

        # 应用变换
        self.corrected_data = np.dot(data, self.rotation_matrix.T)#原因：我采集的data是以行向量存取每组数据的；[ (AB).T = (B.T)(A.T) ]其中B.T是行向量data，A是rotation_matrix；

        print(f"\n✓ Z轴校准矩阵计算完成")

        return self.rotation_matrix

    def calculate_total_calibration_matrix(self, target_vector=np.array([0, 1, 0])):
        """
        计算总校准矩阵：倾斜校正 + 绕Z轴旋转校正
        --------
        1. 先对第一组数据应用倾斜校正矩阵，得到校正后的第一组数据
        2. 计算绕Z轴旋转，使第一组数据的XY方向对齐到target_vector的XY方向
        3. 左乘得到总校准矩阵
        参数：
            target_vector - 目标向量，只取其XY分量作为目标方向
        """
        print("\n" + "="*60)
        print("接下来计算绕Z轴旋转方向的校准矩阵...")
        print("="*60)

        # 步骤1：取第一组原始数据，应用倾斜校正
        first_point     = self.raw_data[0]
        first_corrected = self.rotation_matrix @ first_point
        print(f"  第一组数据倾斜校正后: [{first_corrected[0]:.4f}, {first_corrected[1]:.4f}, {first_corrected[2]:.4f}]")

        # 步骤2：分别计算first_corrected和target_vector在XY平面上的角度，求差值
        angle_current = np.arctan2(first_corrected[1], first_corrected[0])          # 当前XY方向角
        angle_target  = np.arctan2(target_vector[1],   target_vector[0])            # 目标XY方向角
        angle_z       = angle_target - angle_current                                 # 需要绕Z轴旋转的角度
        print(f"  当前XY方向角: {np.degrees(angle_current):.4f} 度")
        print(f"  目标XY方向角: {np.degrees(angle_target ):.4f} 度")
        print(f"  绕Z轴旋转角度: {np.degrees(angle_z):.4f} 度")

        # 步骤3：计算绕Z轴的旋转矩阵
        R_z = self.Rodrigues_rotation_axis_angle_matrix(np.array([0, 0, 1]), angle_z)

        # 验证：旋转后XY方向应与target_vector的XY方向一致
        verify = R_z @ first_corrected
        print(f"  验证旋转后第一组数据: [{verify[0]:.6f}, {verify[1]:.6f}, {verify[2]:.6f}]")

        # 步骤4：左乘得到总校准矩阵
        self.total_calibration_matrix = R_z @ self.rotation_matrix
        print(f"\n  总校准矩阵:")
        for i in range(3):
            print(f"    [{self.total_calibration_matrix[i,0]:>8.6f}, {self.total_calibration_matrix[i,1]:>8.6f}, {self.total_calibration_matrix[i,2]:>8.6f}]")

        # 步骤5：验证总校准矩阵
        is_orthogonal = np.allclose(self.total_calibration_matrix @ self.total_calibration_matrix.T, np.eye(3))
        det = np.linalg.det(self.total_calibration_matrix)
        print(f"\n  矩阵验证:")
        print(f"    是否正交: {is_orthogonal}")
        print(f"    行列式: {det:.6f}")

        # 步骤6：应用总校准矩阵
        self.corrected_data = self.raw_data @ self.total_calibration_matrix.T

        print(f"\n✓ Z轴焊接倾斜&&绕Z轴方向的校准矩阵计算完成")

        return self.total_calibration_matrix
    def print_corrected_statistics(self):
        """打印校准后的数据统计"""
        if self.corrected_data is None:
            print("⚠ 请先运行calculate_correction_matrix()")
            return

        print("\n" + "="*60)
        print("校准后数据统计")
        print("="*60)

        for axis, name in enumerate(['X', 'Y', 'Z']):
            col_data = self.corrected_data[:, axis]
            print(f"{name}轴:")
            print(f"  最小值: {np.min(col_data):>10.2f} μT")
            print(f"  最大值: {np.max(col_data):>10.2f} μT")
            print(f"  均值:   {np.mean(col_data):>10.2f} μT")
            print(f"  标准差: {np.std(col_data):>10.2f} μT")
            print(f"  极差:   {np.max(col_data) - np.min(col_data):>10.2f} μT")

        # 计算XY平面上的半径（校准后）
        radii_corrected = np.sqrt(self.corrected_data[:, 0]**2 + 
                                  self.corrected_data[:, 1]**2)
        
        print(f"\nXY平面半径统计:")
        print(f"  最小值: {np.min(radii_corrected):>10.2f} μT")
        print(f"  最大值: {np.max(radii_corrected):>10.2f} μT")
        print(f"  均值:   {np.mean(radii_corrected):>10.2f} μT")
        print(f"  标准差: {np.std(radii_corrected):>10.2f} μT")
        print(f"  标准差/均值: {np.std(radii_corrected)/np.mean(radii_corrected)*100:.2f}%")

        print("="*60 + "\n")

    def plot_3d_comparison(self):
        """绘制校准前后对比图"""
        print("\n正在生成3D对比图...")

        fig = go.Figure()

        # 原始数据
        fig.add_trace(go.Scatter3d(
            x=self.raw_data[:, 0],
            y=self.raw_data[:, 1],
            z=self.raw_data[:, 2],
            mode='markers',
            marker=dict(
                size=1,
                color='blue',
                opacity=0.7,
                symbol='circle'
            ),
            name='原始数据',
            hovertemplate='X: %{x:.1f}<br>Y: %{y:.1f}<br>Z: %{z:.1f}<extra></extra>'
        ))

        # 校准后的数据
        if self.corrected_data is not None:
            # corrected_data_with_center = self.corrected_data + self.center
            corrected_data_with_center = self.corrected_data
            fig.add_trace(go.Scatter3d(
                x=corrected_data_with_center[:, 0],
                y=corrected_data_with_center[:, 1],
                z=corrected_data_with_center[:, 2],
                mode='markers',
                marker=dict(
                    size=1,
                    color='red',
                    opacity=0.7,
                    symbol='diamond'
                ),
                name='Z轴校准后',
                hovertemplate='X: %{x:.1f}<br>Y: %{y:.1f}<br>Z: %{z:.1f}<extra></extra>'
            ))

        fig.update_layout(
            title='Z轴倾斜校准 - 3D对比<br><sub>蓝色：原始数据，红色：校准后数据</sub>',
            scene=dict(
                xaxis=dict(title='X轴 (μT)', showgrid=True),
                yaxis=dict(title='Y轴 (μT)', showgrid=True),
                zaxis=dict(title='Z轴 (μT)', showgrid=True),
                aspectmode='data'
            ),
            width=1000,
            height=800,
            hovermode='closest',
            showlegend=True
        )

        output_file = Path(self.csv_file).parent.parent / '3d_z_axis_correction.html'
        fig.write_html(str(output_file))
        print(f"✓ 3D对比图已保存: {output_file}")

    def plot_2d_analysis(self):
        """绘制2D分析图"""
        print("\n正在生成2D分析图...")

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        fig.suptitle('Z轴倾斜校准分析图', fontsize=16, fontweight='bold')

        # XY平面对比
        ax = axes[0, 0]
        ax.scatter(self.raw_data[:, 0], self.raw_data[:, 1],
                  label='原始数据', alpha=0.6, s=30, color='blue')
        if self.corrected_data is not None:
            # corrected_with_center = self.corrected_data + self.center
            corrected_with_center = self.corrected_data
            ax.scatter(corrected_with_center[:, 0], corrected_with_center[:, 1],
                      label='校准后', alpha=0.6, s=30, color='red', marker='^')
        ax.set_xlabel('X轴 (μT)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Y轴 (μT)', fontsize=11, fontweight='bold')
        ax.set_title('XY平面对比')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.axis('equal')

        # Z值随旋转角的变化
        ax = axes[0, 1]
        angles = np.arctan2(self.raw_data[:, 1], self.raw_data[:, 0])
        sorted_indices = np.argsort(angles)
        
        ax.plot(np.degrees(angles[sorted_indices]), self.raw_data[sorted_indices, 2],
               'b-o', markersize=3, label='原始Z值', alpha=0.7)
        if self.corrected_data is not None:
            # corrected_with_center = self.corrected_data + self.center
            corrected_with_center = self.corrected_data
            ax.plot(np.degrees(angles[sorted_indices]), corrected_with_center[sorted_indices, 2],
                   'r-s', markersize=3, label='校准后Z值', alpha=0.7)
        ax.set_xlabel('旋转角度 (度)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Z值 (μT)', fontsize=11, fontweight='bold')
        ax.set_title('Z值随旋转角的变化')
        ax.grid(True, alpha=0.3)
        ax.legend()

        # XZ平面对比
        ax = axes[1, 0]
        ax.scatter(self.raw_data[:, 0], self.raw_data[:, 2],
                  label='原始数据', alpha=0.6, s=30, color='blue')
        if self.corrected_data is not None:
            # corrected_with_center = self.corrected_data + self.center
            corrected_with_center = self.corrected_data
            ax.scatter(corrected_with_center[:, 0], corrected_with_center[:, 2],
                      label='校准后', alpha=0.6, s=30, color='red', marker='^')
        ax.set_xlabel('X轴 (μT)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Z轴 (μT)', fontsize=11, fontweight='bold')
        ax.set_title('XZ平面对比')
        ax.grid(True, alpha=0.3)
        ax.legend()

        # YZ平面对比
        ax = axes[1, 1]
        ax.scatter(self.raw_data[:, 1], self.raw_data[:, 2],
                  label='原始数据', alpha=0.6, s=30, color='blue')
        if self.corrected_data is not None:
            # corrected_with_center = self.corrected_data + self.center
            corrected_with_center = self.corrected_data
            ax.scatter(corrected_with_center[:, 1], corrected_with_center[:, 2],
                      label='校准后', alpha=0.6, s=30, color='red', marker='^')
        ax.set_xlabel('Y轴 (μT)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Z轴 (μT)', fontsize=11, fontweight='bold')
        ax.set_title('YZ平面对比')
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()
        output_file = Path(self.csv_file).parent.parent / '2d_z_axis_correction.png'
        plt.savefig(str(output_file), dpi=150, bbox_inches='tight')
        print(f"✓ 2D分析图已保存: {output_file}")
        plt.close()

    def save_transformation_matrix(self):
        """保存线性变换矩阵"""
        print("\n正在保存线性变换矩阵...")

        transformation_data = {
            "description": "Z轴倾斜校准线性变换矩阵",
            # "center": self.center.tolist() if self.center is not None else None,
            "rotation_matrix": self.rotation_matrix.tolist() if self.rotation_matrix is not None else None,
            # "usage": "centered_data = raw_data - center; corrected_centered = centered_data @ rotation_matrix.T; corrected_data = corrected_centered + center",
            "notes": [
                "使用主成分分析(PCA)拟合数据所在平面",
                "最小奇异值对应方向即为真正垂直方向,即为拟合平面的法向量",
                "因输出的法向量方向不确定，强制将拟合平面的法向量变成由原点指向数据平面外部的方向",
                "计算出拟合平面的法向量到你所指定的目标向量所指方向的旋转矩阵",
            ]
        }

        output_file = Path(self.csv_file).parent.parent / 'z_axis_correction_matrix.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(transformation_data, f, indent=2, ensure_ascii=False)

        print(f"✓ 变换矩阵已保存: {output_file}")

        # 打印详细信息
        print("\n" + "="*60)
        print("Z轴倾斜校准线性变换矩阵")
        print("="*60)
        # print(f"数据中心: [{self.center[0]:.4f}, {self.center[1]:.4f}, {self.center[2]:.4f}]")
        print(f"\n旋转矩阵:")
        for i in range(3):
            print(f"  [{self.rotation_matrix[i, 0]:>10.8f}, {self.rotation_matrix[i, 1]:>10.8f}, {self.rotation_matrix[i, 2]:>10.8f}]")
        # print("\n使用方法:")
        # print("  1. 去中心化: centered_data = raw_data - center")
        # print("  2. 应用旋转: corrected_centered = centered_data @ rotation_matrix.T")
        # print("  3. 加回中心: corrected_data = corrected_centered + center")
        print("="*60 + "\n")

    def save_calibrated_data_to_csv(self, output_path=None):
        """将校准后的数据保存为 CSV 文件"""
        if self.corrected_data is None:
            print("错误：尚未进行校准，无法保存")
            return

        # 如果没有指定输出路径，自动生成一个（在原始文件同目录）
        if output_path is None:
            from pathlib import Path
            original = Path(self.csv_file)
            output_path = original.with_name(original.stem + '_calibrated' + original.suffix)

        # 保存为 CSV，三列，保留6位小数（可调整）
        # np.savetxt(
        #     output_path,
        #     self.calibrated_data,
        #     delimiter=',',
        #     fmt='%.6f',           # 浮点数精度，可改成 %.4f 或 %g
        #     header='X,Y,Z',       # 可选：加表头（如果原始文件有表头）
        #     comments=''           # 去掉默认的 # 注释符号
        # )

        # corrected_data_with_center = self.corrected_data + self.center
        corrected_data_with_center = self.corrected_data
        np.savetxt(
                output_path,
                corrected_data_with_center.astype(np.int32),   # 转为整数（四舍五入后取整）
                delimiter=',',
                fmt='%d',                                # %d 表示带符号的十进制整数
                comments='',                             # 无注释
                header=''                                # 明确空表头（不写任何东西）
            )
        print(f"\n✓ 校准数据已保存到: {output_path}")
        print(f"   共 {len(self.corrected_data)} 行")

def main():
    """主程序"""
    # 数据文件路径
    csv_file = Path(__file__).parent.parent / '5.椭球拟合变换成球后输出的水平旋转数据.csv'

    print("="*60)
    print("磁力计Z轴倾斜校准工具")
    print("基于水平旋转数据计算线性变换矩阵")
    print("="*60)

    # 创建校准对象
    corrector = MagnetometerAxisCorrection(str(csv_file))

    # 打印原始数据统计
    # corrector.print_statistics()

    # 计算焊接倾斜校准矩阵
    corrector.calculate_Z_Axis_Inclination_matrix(Objective_direction=np.array([0, 0, -1]))#转到目的Z轴的负方向；


    #计算绕Z轴方向校准矩阵
    corrector.calculate_total_calibration_matrix(target_vector=np.array([0, 1, 0]))#转到目的XY方向的正Y轴方向；

    # 打印校准后数据统计
    # corrector.print_corrected_statistics()

    # 生成可视化
    corrector.plot_3d_comparison()
    corrector.plot_2d_analysis()

    # 保存变换矩阵
    # corrector.save_transformation_matrix()

    csv_file = Path(__file__).parent.parent / '6.水平旋转数据矫正后.csv'
    corrector.save_calibrated_data_to_csv(str(csv_file))

    print("\n生成的文件:")
    print("  1. 3d_z_axis_correction.html - 3D对比图（交互式）")
    print("  2. 2d_z_axis_correction.png - 2D分析图")
    print("  3. z_axis_correction_matrix.json - 变换矩阵参数")


if __name__ == "__main__":
    main()
