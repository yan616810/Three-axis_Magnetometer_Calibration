import plotly.graph_objects as go
from pathlib import Path
import csv
import numpy as np


def load_data(csv_file):
    """从CSV文件加载数据"""
    data = []
    with open(csv_file, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            try:
                x = float(row[0])
                y = float(row[1])
                z = float(row[2])
                data.append([x, y, z])
            except (ValueError, IndexError):
                continue
    raw_data = np.array(data)
    print(f"✓ 已加载 {len(raw_data)} 个数据点")
    return raw_data

def plot_3d_interactive(csv_file, raw_data, calibrated_data):
    """使用Plotly创建交互式3D图表"""
    print("\n正在生成交互式3D图表...")
    fig = go.Figure()
    # 校准前的数据
    if raw_data is not None:
        # 原始数据
        fig.add_trace(go.Scatter3d(
            x=raw_data[:, 0],
            y=raw_data[:, 1],
            z=raw_data[:, 2],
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
    if calibrated_data is not None:
        fig.add_trace(go.Scatter3d(
            x=calibrated_data[:, 0],
            y=calibrated_data[:, 1],
            z=calibrated_data[:, 2],
            mode='markers',
            marker=dict(
                size=1,
                color='red',
                opacity=0.7,
                symbol='diamond'
            ),
            name='校准后数据',
            hovertemplate='X: %{x:.1f}<br>Y: %{y:.1f}<br>Z: %{z:.1f}<extra></extra>'
        ))
    # 更新布局
    fig.update_layout(
        title='3轴磁力计数据 - 交互式3D视图<br><sub>可拖动、缩放和旋转</sub>',
        scene=dict(
            xaxis=dict(title='X轴 (LSB)', showgrid=True),
            yaxis=dict(title='Y轴 (LSB)', showgrid=True),
            zaxis=dict(title='Z轴 (LSB)', showgrid=True),
            aspectmode='data'
        ),
        width=1000,
        height=800,
        hovermode='closest',
        showlegend=True
    )
    output_file = Path(csv_file).parent / '3d_interactive_plot.html'
    fig.write_html(str(output_file))
    print(f"✓ 3D交互式图表已保存: {output_file}")

def main():
    # 数据文件路径
    csv_file = Path(__file__).parent.parent / '4.椭球拟合变换成球后输出的全向数据.csv'
    raw_data = load_data(csv_file)

    csv_file = Path(__file__).parent.parent / '6.水平旋转数据矫正后.csv'
    raw_data2 = load_data(csv_file)

    # 生成可视化
    plot_3d_interactive(csv_file, raw_data, raw_data2)

    # mag.plot_2d_projections()
    # mag.plot_3d_matplotlib()
        
    print("✓ 所有处理完成！")
    print("\n生成的文件:")
    print("  1. 3d_interactive_plot.html - 交互式3D图表（可拖动）")


if __name__ == "__main__":
    main()
