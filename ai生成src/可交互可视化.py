#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
交互式磁力计校准可视化程序
支持3D旋转、拖拽、缩放、平移等交互操作
"""

import os
import json
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

# 获取项目根目录
current_file = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_file))
src_dir = os.path.dirname(current_file)


def load_data():
    """加载数据和校准参数"""
    # 加载原始数据
    data_random = np.loadtxt(
        os.path.join(project_root, 'magnetometer_data.csv'),
        delimiter=',',
        skiprows=0
    )
    
    data_horizontal = np.loadtxt(
        os.path.join(project_root, 'magnetometer_data_h.csv'),
        delimiter=',',
        skiprows=0
    )
    
    # 加载校准参数
    with open(os.path.join(project_root, 'calibration_results.json'), 'r') as f:
        params = json.load(f)
    
    return data_random, data_horizontal, params


def apply_calibration(data, params):
    """应用校准"""
    bias = np.array(params['bias'])
    cal_matrix = np.array(params['calibration_matrix'])
    rot_matrix = np.array(params['rotation_matrix'])
    
    # 三步校准
    step1 = data - bias
    step2 = step1 @ cal_matrix.T
    step3 = step2 @ rot_matrix.T
    
    return step1, step2, step3


def calculate_distances(data):
    """计算到原点的距离"""
    return np.linalg.norm(data, axis=1)


def create_3d_scatter_compare(data_raw, data_calibrated, title, filename):
    """创建可拖拽旋转的3D对比散点图"""
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]],
        subplot_titles=('原始数据', '校准后数据'),
        horizontal_spacing=0.12
    )
    
    # 原始数据
    fig.add_trace(
        go.Scatter3d(
            x=data_raw[:, 0],
            y=data_raw[:, 1],
            z=data_raw[:, 2],
            mode='markers',
            marker=dict(
                size=3,
                color=calculate_distances(data_raw),
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(x=0.46, len=0.4, title='距离')
            ),
            name='原始数据',
            text=[f'({x:.1f}, {y:.1f}, {z:.1f})<br>距离: {d:.1f}' 
                  for x, y, z, d in zip(data_raw[:, 0], data_raw[:, 1], data_raw[:, 2], 
                                       calculate_distances(data_raw))],
            hovertemplate='%{text}<extra></extra>',
            showlegend=False
        ),
        row=1, col=1
    )
    
    # 校准后数据
    distances_cal = calculate_distances(data_calibrated)
    fig.add_trace(
        go.Scatter3d(
            x=data_calibrated[:, 0],
            y=data_calibrated[:, 1],
            z=data_calibrated[:, 2],
            mode='markers',
            marker=dict(
                size=3,
                color=distances_cal,
                colorscale='Plasma',
                showscale=True,
                colorbar=dict(x=1.08, len=0.4, title='距离')
            ),
            name='校准后数据',
            text=[f'({x:.1f}, {y:.1f}, {z:.1f})<br>距离: {d:.1f}' 
                  for x, y, z, d in zip(data_calibrated[:, 0], data_calibrated[:, 1], 
                                       data_calibrated[:, 2], distances_cal)],
            hovertemplate='%{text}<extra></extra>',
            showlegend=False
        ),
        row=1, col=2
    )
    
    # 更新布局
    fig.update_layout(
        title=dict(text=title, font=dict(size=18)),
        height=700,
        showlegend=False,
        hovermode='closest',
        font=dict(size=12),
        margin=dict(l=0, r=0, b=0, t=50)
    )
    
    # 更新轴
    for i in [1, 2]:
        fig.update_xaxes(title_text='X (μT)', row=1, col=i)
        fig.update_yaxes(title_text='Y (μT)', row=1, col=i)
        fig.update_scenes(
            xaxis_title='X (μT)',
            yaxis_title='Y (μT)',
            zaxis_title='Z (μT)',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
            row=1, col=i
        )
    
    fig.write_html(os.path.join(project_root, 'interactive', filename))
    print(f"  ✓ {filename}")


def create_calibration_stages(data_raw, params, filename):
    """创建校准过程4阶段对比（交互式）"""
    bias = np.array(params['bias'])
    cal_matrix = np.array(params['calibration_matrix'])
    rot_matrix = np.array(params['rotation_matrix'])
    
    # 计算各阶段数据
    step0 = data_raw
    step1 = data_raw - bias
    step2 = step1 @ cal_matrix.T
    step3 = step2 @ rot_matrix.T
    
    stages = [
        ('原始数据', step0, 'Blues'),
        ('去硬铁偏置', step1, 'Greens'),
        ('软铁校准', step2, 'Oranges'),
        ('旋转校准', step3, 'Reds')
    ]
    
    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}],
               [{'type': 'scatter3d'}, {'type': 'scatter3d'}]],
        subplot_titles=[name for name, _, _ in stages],
        vertical_spacing=0.12,
        horizontal_spacing=0.12
    )
    
    positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
    
    for (name, data, colorscale), (row, col) in zip(stages, positions):
        distances = calculate_distances(data)
        mean_dist = np.mean(distances)
        std_dist = np.std(distances)
        
        fig.add_trace(
            go.Scatter3d(
                x=data[:, 0],
                y=data[:, 1],
                z=data[:, 2],
                mode='markers',
                marker=dict(
                    size=2.5,
                    color=distances,
                    colorscale=colorscale,
                    showscale=True,
                    colorbar=dict(
                        x=1.12 if col == 2 else 0.46,
                        y=0.75 if row == 1 else 0.25,
                        len=0.35,
                        title='距离<br>(μT)'
                    )
                ),
                text=[f'距离: {d:.1f}' for d in distances],
                hovertemplate='%{text}<extra></extra>',
                showlegend=False,
                name=name
            ),
            row=row, col=col
        )
        
        # 添加统计信息
        fig.add_annotation(
            text=f'平均: {mean_dist:.1f} μT<br>标差: {std_dist:.1f} μT',
            xref='paper', yref='paper',
            x=0.25 if col == 1 else 0.75,
            y=0.95 if row == 1 else 0.45,
            showarrow=False,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='black',
            borderwidth=1,
            font=dict(size=10)
        )
    
    fig.update_layout(
        title=dict(text='校准过程详解（4步）', font=dict(size=18)),
        height=900,
        showlegend=False,
        hovermode='closest',
        font=dict(size=11),
        margin=dict(l=0, r=80, b=0, t=50)
    )
    
    # 更新所有场景
    for i in range(1, 5):
        row = (i - 1) // 2 + 1
        col = (i - 1) % 2 + 1
        fig.update_scenes(
            xaxis_title='X' if col == 1 else '',
            yaxis_title='Y' if col == 1 else '',
            zaxis_title='Z' if col == 1 else '',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
            row=row, col=col
        )
    
    fig.write_html(os.path.join(project_root, 'interactive', filename))
    print(f"  ✓ {filename}")


def create_2d_projections_interactive(data_raw, data_calibrated, filename):
    """创建交互式2D投影对比"""
    fig = make_subplots(
        rows=2, cols=3,
        specs=[[{'type': 'scatter'}, {'type': 'scatter'}, {'type': 'scatter'}],
               [{'type': 'scatter'}, {'type': 'scatter'}, {'type': 'scatter'}]],
        subplot_titles=('XY平面 (原始)', 'XZ平面 (原始)', 'YZ平面 (原始)',
                       'XY平面 (校准)', 'XZ平面 (校准)', 'YZ平面 (校准)'),
        vertical_spacing=0.15,
        horizontal_spacing=0.1
    )
    
    pairs = [('X', 'Y', 0), ('X', 'Z', 1), ('Y', 'Z', 2)]
    
    # 原始数据
    dist_raw = calculate_distances(data_raw)
    for idx, (ax1, ax2, pidx) in enumerate(pairs):
        fig.add_trace(
            go.Scatter(
                x=data_raw[:, pidx if ax1 == 'X' else (1 if ax1 == 'Y' else 2)],
                y=data_raw[:, (1 if ax2 == 'Y' else (2 if ax2 == 'Z' else 0))],
                mode='markers',
                marker=dict(size=4, color=dist_raw, colorscale='Viridis', opacity=0.6),
                text=[f'{ax1}: {x:.1f}<br>{ax2}: {y:.1f}' 
                      for x, y in zip(
                          data_raw[:, pidx if ax1 == 'X' else (1 if ax1 == 'Y' else 2)],
                          data_raw[:, (1 if ax2 == 'Y' else (2 if ax2 == 'Z' else 0))]
                      )],
                hovertemplate='%{text}<extra></extra>',
                showlegend=False
            ),
            row=1, col=idx+1
        )
        fig.update_xaxes(title_text=f'{ax1} (μT)', row=1, col=idx+1)
        fig.update_yaxes(title_text=f'{ax2} (μT)', row=1, col=idx+1)
        fig.update_yaxes(scaleanchor=f'x{idx+1}', scaleratio=1, row=1, col=idx+1)
        fig.update_xaxes(scaleanchor=f'y{idx+1}', scaleratio=1, row=1, col=idx+1)
    
    # 校准后数据
    dist_cal = calculate_distances(data_calibrated)
    for idx, (ax1, ax2, pidx) in enumerate(pairs):
        fig.add_trace(
            go.Scatter(
                x=data_calibrated[:, pidx if ax1 == 'X' else (1 if ax1 == 'Y' else 2)],
                y=data_calibrated[:, (1 if ax2 == 'Y' else (2 if ax2 == 'Z' else 0))],
                mode='markers',
                marker=dict(size=4, color=dist_cal, colorscale='Plasma', opacity=0.6),
                text=[f'{ax1}: {x:.1f}<br>{ax2}: {y:.1f}' 
                      for x, y in zip(
                          data_calibrated[:, pidx if ax1 == 'X' else (1 if ax1 == 'Y' else 2)],
                          data_calibrated[:, (1 if ax2 == 'Y' else (2 if ax2 == 'Z' else 0))]
                      )],
                hovertemplate='%{text}<extra></extra>',
                showlegend=False
            ),
            row=2, col=idx+1
        )
        fig.update_xaxes(title_text=f'{ax1} (μT)', row=2, col=idx+1)
        fig.update_yaxes(title_text=f'{ax2} (μT)', row=2, col=idx+1)
        fig.update_yaxes(scaleanchor=f'x{7+idx}', scaleratio=1, row=2, col=idx+1)
        fig.update_xaxes(scaleanchor=f'y{7+idx}', scaleratio=1, row=2, col=idx+1)
    
    fig.update_layout(
        title=dict(text='校准前后2D投影对比（可拖拽、缩放）', font=dict(size=16)),
        height=900,
        showlegend=False,
        hovermode='closest',
        font=dict(size=11)
    )
    
    fig.write_html(os.path.join(project_root, 'interactive', filename))
    print(f"  ✓ {filename}")


def create_water_level_analysis_interactive(data_h, params, filename):
    """创建交互式水平旋转数据分析"""
    bias = np.array(params['bias'])
    cal_matrix = np.array(params['calibration_matrix'])
    rot_matrix = np.array(params['rotation_matrix'])
    
    # 校准
    step1 = data_h - bias
    step2 = step1 @ cal_matrix.T
    step3 = step2 @ rot_matrix.T
    
    # 创建子图：3D原始、3D校准、XY俯视图、距离时间序列
    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}],
               [{'type': 'scatter', 'secondary_y': False}, {'type': 'scatter'}]],
        subplot_titles=('原始旋转轨迹', '校准后旋转轨迹', 'XY平面俯视图', '距离和角度时间序列'),
        vertical_spacing=0.15,
        horizontal_spacing=0.12
    )
    
    # 原始数据3D
    fig.add_trace(
        go.Scatter3d(
            x=data_h[:, 0],
            y=data_h[:, 1],
            z=data_h[:, 2],
            mode='lines+markers',
            marker=dict(size=2, color=list(range(len(data_h))), colorscale='Blues'),
            line=dict(color='blue', width=2),
            text=[f'点 {i}: ({x:.1f}, {y:.1f}, {z:.1f})' 
                  for i, (x, y, z) in enumerate(data_h)],
            hovertemplate='%{text}<extra></extra>',
            name='轨迹'
        ),
        row=1, col=1
    )
    
    # 校准后数据3D
    fig.add_trace(
        go.Scatter3d(
            x=step3[:, 0],
            y=step3[:, 1],
            z=step3[:, 2],
            mode='lines+markers',
            marker=dict(size=2, color=list(range(len(step3))), colorscale='Reds'),
            line=dict(color='red', width=2),
            text=[f'点 {i}: ({x:.1f}, {y:.1f}, {z:.1f})' 
                  for i, (x, y, z) in enumerate(step3)],
            hovertemplate='%{text}<extra></extra>',
            name='轨迹'
        ),
        row=1, col=2
    )
    
    # XY平面俯视图（原始+校准）
    fig.add_trace(
        go.Scatter(
            x=data_h[:, 0],
            y=data_h[:, 1],
            mode='lines+markers',
            marker=dict(size=4, color=list(range(len(data_h))), colorscale='Blues'),
            line=dict(color='blue', width=2, dash='dash'),
            name='原始',
            text=[f'点 {i}: ({x:.1f}, {y:.1f})' for i, (x, y) in enumerate(data_h[:, :2])],
            hovertemplate='%{text}<extra></extra>'
        ),
        row=2, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=step3[:, 0],
            y=step3[:, 1],
            mode='lines+markers',
            marker=dict(size=4, color=list(range(len(step3))), colorscale='Reds'),
            line=dict(color='red', width=2),
            name='校准后',
            text=[f'点 {i}: ({x:.1f}, {y:.1f})' for i, (x, y) in enumerate(step3[:, :2])],
            hovertemplate='%{text}<extra></extra>'
        ),
        row=2, col=1
    )
    
    # 距离时间序列
    dist_raw = calculate_distances(data_h)
    dist_cal = calculate_distances(step3)
    indices = np.arange(len(data_h))
    
    fig.add_trace(
        go.Scatter(
            x=indices,
            y=dist_raw,
            mode='lines+markers',
            name='原始距离',
            line=dict(color='blue', width=2, dash='dash'),
            marker=dict(size=4),
            text=[f'序号 {i}: {d:.1f} μT' for i, d in enumerate(dist_raw)],
            hovertemplate='%{text}<extra></extra>'
        ),
        row=2, col=2
    )
    
    fig.add_trace(
        go.Scatter(
            x=indices,
            y=dist_cal,
            mode='lines+markers',
            name='校准距离',
            line=dict(color='red', width=2),
            marker=dict(size=4),
            text=[f'序号 {i}: {d:.1f} μT' for i, d in enumerate(dist_cal)],
            hovertemplate='%{text}<extra></extra>'
        ),
        row=2, col=2
    )
    
    # 更新轴标签
    fig.update_scenes(
        xaxis_title='X (μT)',
        yaxis_title='Y (μT)',
        zaxis_title='Z (μT)',
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
        row=1, col=1
    )
    fig.update_scenes(
        xaxis_title='X (μT)',
        yaxis_title='Y (μT)',
        zaxis_title='Z (μT)',
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
        row=1, col=2
    )
    
    fig.update_xaxes(title_text='X (μT)', row=2, col=1)
    fig.update_yaxes(title_text='Y (μT)', row=2, col=1)
    fig.update_xaxes(title_text='序号', row=2, col=2)
    fig.update_yaxes(title_text='距离 (μT)', row=2, col=2)
    
    fig.update_layout(
        title=dict(text='水平旋转数据分析（交互式3D和2D）', font=dict(size=16)),
        height=900,
        showlegend=True,
        hovermode='closest',
        font=dict(size=11),
        legend=dict(x=0.7, y=0.95)
    )
    
    fig.write_html(os.path.join(project_root, 'interactive', filename))
    print(f"  ✓ {filename}")


def create_comprehensive_dashboard(data_raw, data_calibrated, params):
    """创建综合仪表板"""
    dist_raw = calculate_distances(data_raw)
    dist_cal = calculate_distances(data_calibrated)
    
    fig = go.Figure()
    
    # 添加多个3D子图作为下拉菜单
    views = [
        ('全部数据对比-默认视角', 
         dict(eye=dict(x=1.5, y=1.5, z=1.2))),
        ('全部数据对比-顶部视角', 
         dict(eye=dict(x=0, y=0, z=2))),
        ('全部数据对比-侧面视角', 
         dict(eye=dict(x=2, y=0, z=0))),
    ]
    
    # 创建按钮
    buttons = []
    for i, (view_name, camera) in enumerate(views):
        buttons.append(
            dict(
                label=view_name,
                method='relayout',
                args=[{'scene.camera': camera}]
            )
        )
    
    # 初始数据
    fig.add_trace(
        go.Scatter3d(
            x=data_raw[:, 0],
            y=data_raw[:, 1],
            z=data_raw[:, 2],
            mode='markers',
            marker=dict(
                size=3,
                color=dist_raw,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title='距离<br>(μT)')
            ),
            name='原始数据',
            text=[f'({x:.1f}, {y:.1f}, {z:.1f})<br>距离: {d:.1f}' 
                  for x, y, z, d in zip(data_raw[:, 0], data_raw[:, 1], data_raw[:, 2], dist_raw)],
            hovertemplate='%{text}<extra></extra>',
            visible=True
        )
    )
    
    fig.add_trace(
        go.Scatter3d(
            x=data_calibrated[:, 0],
            y=data_calibrated[:, 1],
            z=data_calibrated[:, 2],
            mode='markers',
            marker=dict(
                size=3,
                color=dist_cal,
                colorscale='Plasma',
                showscale=True,
                colorbar=dict(title='距离<br>(μT)')
            ),
            name='校准后数据',
            text=[f'({x:.1f}, {y:.1f}, {z:.1f})<br>距离: {d:.1f}' 
                  for x, y, z, d in zip(data_calibrated[:, 0], data_calibrated[:, 1], 
                                       data_calibrated[:, 2], dist_cal)],
            hovertemplate='%{text}<extra></extra>',
            visible=True
        )
    )
    
    fig.update_layout(
        updatemenus=[
            dict(
                buttons=buttons,
                direction='down',
                pad={'r': 10, 't': 10},
                showactive=True,
                x=0.0,
                xanchor='left',
                y=1.15,
                yanchor='top'
            )
        ],
        title=dict(text='交互式校准数据对比<br><sub>可拖拽旋转、缩放、平移 | 切换视角</sub>', 
                  font=dict(size=18)),
        scene=dict(
            xaxis_title='X (μT)',
            yaxis_title='Y (μT)',
            zaxis_title='Z (μT)',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2))
        ),
        height=800,
        hovermode='closest',
        font=dict(size=12),
        showlegend=True,
        margin=dict(t=100)
    )
    
    fig.write_html(os.path.join(project_root, 'interactive', '00_综合仪表板.html'))
    print(f"  ✓ 00_综合仪表板.html")


def main():
    """主函数"""
    print("=" * 80)
    print("磁力计数据交互式可视化程序")
    print("=" * 80)
    
    # 创建输出目录
    interactive_dir = os.path.join(project_root, 'interactive')
    os.makedirs(interactive_dir, exist_ok=True)
    
    # 加载数据
    print("\n[1] 加载数据...")
    data_raw, data_h, params = load_data()
    print(f"  ✓ 加载完成　")
    print(f"    - 随机方向数据: {data_raw.shape}")
    print(f"    - 水平旋转数据: {data_h.shape}")
    
    # 应用校准
    print("\n[2] 应用校准...")
    step1, step2, data_calibrated = apply_calibration(data_raw, params)
    print(f"  ✓ 校准完成　")
    
    # 生成交互式图表
    print("\n[3] 生成交互式图表（可拖拽、旋转、缩放）...")
    
    print("\n  交互式HTML文件：")
    
    create_comprehensive_dashboard(data_raw, data_calibrated, params)
    create_3d_scatter_compare(data_raw, data_calibrated, 
                             '交互式3D对比 - 可拖拽旋转和缩放', 
                             '01_3D对比.html')
    create_calibration_stages(data_raw, params, '02_校准过程4阶段.html')
    create_2d_projections_interactive(data_raw, data_calibrated, '03_2D投影对比.html')
    create_water_level_analysis_interactive(data_h, params, '04_水平旋转分析.html')
    
    # 创建索引HTML
    create_index_html(interactive_dir)
    
    print("\n[4] 输出统计信息...")
    
    dist_raw = calculate_distances(data_raw)
    dist_cal = calculate_distances(data_calibrated)
    
    print(f"\n  校准效果统计：")
    print(f"  ├─ 原始距离　: 均值 {np.mean(dist_raw):.2f}±{np.std(dist_raw):.2f} μT")
    print(f"  ├─ 校准距离　: 均值 {np.mean(dist_cal):.2f}±{np.std(dist_cal):.2f} μT")
    print(f"  └─ 改进幅度　: {(1 - np.std(dist_cal)/np.std(dist_raw))*100:.1f}% ↓")
    
    print("\n" + "=" * 80)
    print("✨ 交互式可视化完成！")
    print(f"📁 所有HTML文件已保存到: {interactive_dir}/")
    print(f"🌐 打开任何HTML文件即可在浏览器中交互观察")
    print("=" * 80 + "\n")


def create_index_html(interactive_dir):
    """创建交互式图表索引页面"""
    html_content = """
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>磁力计校准-交互式可视化</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 40px 20px;
            }
            .container {
                max-width: 1200px;
                margin: 0 auto;
                background: white;
                border-radius: 20px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                padding: 50px;
            }
            h1 {
                color: #333;
                margin-bottom: 10px;
                text-align: center;
                font-size: 2.5em;
            }
            .subtitle {
                text-align: center;
                color: #666;
                margin-bottom: 40px;
                font-size: 1.1em;
            }
            .grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 30px;
                margin-bottom: 30px;
            }
            @media (max-width: 768px) {
                .grid { grid-template-columns: 1fr; }
            }
            .card {
                background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                border-radius: 15px;
                padding: 25px;
                cursor: pointer;
                transition: all 0.3s ease;
                border-left: 5px solid #667eea;
            }
            .card:hover {
                transform: translateY(-5px);
                box-shadow: 0 15px 40px rgba(102, 126, 234, 0.3);
                border-left-color: #764ba2;
            }
            .card h3 {
                color: #333;
                margin-bottom: 10px;
                font-size: 1.3em;
            }
            .card p {
                color: #666;
                line-height: 1.6;
                margin-bottom: 15px;
                font-size: 0.95em;
            }
            .card a {
                display: inline-block;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 10px 25px;
                border-radius: 25px;
                text-decoration: none;
                font-weight: bold;
                transition: all 0.3s ease;
            }
            .card a:hover {
                transform: scale(1.05);
                box-shadow: 0 10px 25px rgba(102, 126, 234, 0.4);
            }
            .features {
                background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                border-radius: 15px;
                padding: 25px;
                margin-top: 40px;
            }
            .features h2 {
                color: #333;
                margin-bottom: 15px;
                font-size: 1.5em;
            }
            .features ul {
                list-style: none;
                columns: 2;
                gap: 20px;
            }
            .features li {
                color: #555;
                margin-bottom: 10px;
                padding-left: 30px;
                position: relative;
                line-height: 1.6;
            }
            .features li:before {
                content: "✓";
                position: absolute;
                left: 0;
                color: #667eea;
                font-weight: bold;
                font-size: 1.2em;
            }
            .emoji { font-size: 1.2em; margin-right: 5px; }
            .footer {
                text-align: center;
                margin-top: 40px;
                color: #999;
                font-size: 0.9em;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🧲 磁力计三轴校准</h1>
            <p class="subtitle">交互式可视化中心 | 可拖拽、旋转、缩放、平移</p>
            
            <div class="grid">
                <div class="card">
                    <h3><span class="emoji">📊</span>综合仪表板</h3>
                    <p>一览校准前后的完整数据对比，支持多种视角切换</p>
                    <a href="00_综合仪表板.html" target="_blank">打开仪表板 →</a>
                </div>
                
                <div class="card">
                    <h3><span class="emoji">📈</span>3D对比分析</h3>
                    <p>原始数据与校准后数据的并排3D可视化对比</p>
                    <a href="01_3D对比.html" target="_blank">打开对比图 →</a>
                </div>
                
                <div class="card">
                    <h3><span class="emoji">🔄</span>校准过程详解</h3>
                    <p>完整展示四步校准过程：原始→去偏置→软铁校准→旋转校准</p>
                    <a href="02_校准过程4阶段.html" target="_blank">打开详解 →</a>
                </div>
                
                <div class="card">
                    <h3><span class="emoji">📐</span>2D投影对比</h3>
                    <p>XY/XZ/YZ三个平面投影的交互式对比分析</p>
                    <a href="03_2D投影对比.html" target="_blank">打开投影 →</a>
                </div>
                
                <div class="card">
                    <h3><span class="emoji">🌍</span>水平旋转分析</h3>
                    <p>PCB水平旋转的3D轨迹和2D俯视分析，识别磁北方向</p>
                    <a href="04_水平旋转分析.html" target="_blank">打开分析 →</a>
                </div>
            </div>
            
            <div class="features">
                <h2>✨ 交互功能</h2>
                <ul>
                    <li><strong>拖拽旋转</strong> - 左键拖拽可自由旋转3D视图</li>
                    <li><strong>缩放</strong> - 滚轮缩放或双指缩放</li>
                    <li><strong>平移</strong> - 右键拖拽可平移视图</li>
                    <li><strong>悬停信息</strong> - 鼠标悬停查看详细数据</li>
                    <li><strong>导出</strong> - 右上角菜单可保存图像</li>
                    <li><strong>图例切换</strong> - 点击图例项切换显示/隐藏</li>
                    <li><strong>视角切换</strong> - 部分图表支持不同视角切换按钮</li>
                    <li><strong>实时统计</strong> - 图表中显示实时数据统计</li>
                </ul>
            </div>
            
            <div class="footer">
                <p>💡 提示：建议在现代网络浏览器（Chrome、Firefox、Safari、Edge）中打开</p>
                <p>📱 支持台式电脑、平板和手机上的交互操作</p>
            </div>
        </div>
    </body>
    </html>
    """
    
    with open(os.path.join(interactive_dir, 'index.html'), 'w', encoding='utf-8') as f:
        f.write(html_content)


if __name__ == '__main__':
    main()
