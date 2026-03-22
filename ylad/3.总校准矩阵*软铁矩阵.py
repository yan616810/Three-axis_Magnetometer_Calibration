import numpy as np

# 软铁校准矩阵（缩放矩阵）
Soft_Iron_Scale_matrix = np.array([
    [1.186597 ,0.000000 ,0.000000   ],
    [0.000000 ,1.209756 ,0.000000   ],
    [0.000000 ,0.000000 ,1.189284   ]
])

#焊接倾斜校准矩阵 + 绕Z轴旋转校准矩阵
z = np.array([
    [-0.998907, 0.029077, -0.036604],
    [-0.032920, -0.993476, 0.109190],
    [-0.033190, 0.110275, 0.993347]    
])

total_calibration_matrix = z @ Soft_Iron_Scale_matrix

print(f"软铁校准矩阵 + 焊接倾斜校准矩阵 + 绕Z轴旋转校准矩阵:\n{total_calibration_matrix}")