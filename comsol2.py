import numpy as np
import os
import mph
import argparse
import traceback
import jpype  # 导入 jpype 以处理 Java 类型转换

# ---------------------- 翼型参数类 ----------------------
class ThetaParameters:
    def __init__(self, Tt=0.75, Ts=1.0, Ta=0.02, Tad=0.5, Twa=0.4, Tb=0.12):
        self.Tt = Tt    
        self.Ts = Ts    
        self.Ta = Ta    
        self.Tad = Tad  
        self.Twa = Twa  
        self.Tb = Tb    

# ---------------------- 坐标生成逻辑 ----------------------
def generate_airfoil_coords(x_center, y_center, chord, m, p, t):
    N = 61  
    x_c = np.linspace(0, 1, N)
    yt = (t / 0.2) * (0.2969*np.sqrt(x_c) - 0.1260*x_c - 0.3516*x_c**2 + 0.2843*x_c**3 - 0.1015*x_c**4)
    yt *= chord
    yc = np.zeros(N)
    dyc_dx = np.zeros(N)
    if m > 0:
        for i, xc in enumerate(x_c):
            if xc < p:
                yc[i] = (m / p**2) * (2*p*xc - xc**2)
                dyc_dx[i] = (m / p**2) * (2*p - 2*xc)
            else:
                yc[i] = (m / (1-p)**2) * ((1-2*p) + 2*p*xc - xc**2)
                dyc_dx[i] = (m / (1-p)**2) * (2*p - 2*xc)
        yc *= chord
    slope_angle = np.arctan(dyc_dx)
    xu = x_center + (x_c * chord - yt * np.sin(slope_angle))
    yu = y_center + (yc + yt * np.cos(slope_angle))
    xl = x_center + (x_c * chord + yt * np.sin(slope_angle))
    yl = y_center + (yc - yt * np.cos(slope_angle))
    full_x = np.concatenate([xu, xl[::-1], [xu[0]]])
    full_y = np.concatenate([yu, yl[::-1], [yu[0]]])
    return np.vstack((full_x, full_y)).T

# ---------------------- COMSOL 建模核心函数 ----------------------
def create_model_with_mph(params, scale, model_name):
    print("🚀 正在启动 COMSOL 客户端...")
    client = mph.start()
    model = client.create('NACA_Automation_Project')
    pymodel = model.java 
    
    # 物理参数
    chord = scale
    m, p, t = params.Ta * scale, params.Twa, params.Tb * scale
    L_horizontal = (params.Ts + 1.0) * scale 
    L_vertical = params.Tt * scale
    
    # 1. 创建组件和几何
    comp1 = pymodel.component().create('comp1', True)
    geom1 = comp1.geom().create('geom1', 2)
    
    num_rows, num_cols = 3, 8
    curve_tags = []
    
    print(f"📦 正在几何中生成 {num_rows}x{num_cols} 个翼型单元...")
    for j in range(num_rows):
        for i in range(num_cols):
            x_offset = i * L_horizontal + (j % 2 != 0) * (params.Tad * scale)
            y_offset = (j - (num_rows - 1) / 2) * L_vertical
            coords = generate_airfoil_coords(x_offset, y_offset, chord, m, p, t)
            
            tag = f'ic_{j}_{i}'
            ic = geom1.feature().create(tag, 'InterpolationCurve')
            ic.set('table', coords.tolist()) 
            ic.set('type', 'closed') 
            curve_tags.append(tag)
    
    # 2. 创建流场背景
    print("⬛ 创建流场背景矩形...")
    rect = geom1.feature().create('rect1', 'Rectangle')
    rect.set('size', [30 * scale, 15 * scale])
    rect.set('pos', [-5 * scale, -7.5 * scale])
    
    # 3. 转化为实体
    print("💎 正在将闭合曲线转化为实体平面...")
    conv = geom1.feature().create('csol1', 'ConvertToSolid')
    conv.selection('input').set(curve_tags)
    
    # 4. 布尔运算
    print("✂️ 正在执行差集运算 (背景减去翼型)...")
    diff = geom1.feature().create('dif1', 'Difference')
    diff.selection('input').set('rect1')
    diff.selection('input2').set('csol1')
    
    print("⏳ 正在编译几何结构...")
    geom1.run() 
    
    # 5. 网格划分 (修复点：显式转换 Java 类型)
    print("🕸️ 正在生成物理场控制网格...")
    mesh1 = comp1.mesh().create('mesh1', 'geom1')
    
    # 使用 jpype.java.lang.Integer 明确告诉 Java 这是一个整数 3
    # 避免 boolean 和 int 之间的重载歧义
    mesh1.feature('size').set('hauto', jpype.java.lang.Integer(3)) 
    
    mesh1.run()
    
    # 6. 保存 MPH 模型文件
    save_path = os.path.abspath(model_name)
    model.save(save_path)
    print(f"\n🎉 流程成功执行完毕！")
    print(f"✅ 模型文件已保存至: {save_path}")

# ---------------------- 程序入口 ----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="COMSOL NACA Airfoil Array Script")
    parser.add_argument('--Ta', type=float, default=0.02)
    parser.add_argument('--Tb', type=float, default=0.12)
    parser.add_argument('--scale', type=float, default=1.0)
    parser.add_argument('--name', type=str, default="naca_array_final.mph")
    
    args = parser.parse_args()
    params = ThetaParameters(Ta=args.Ta, Tb=args.Tb)
    
    try:
        create_model_with_mph(params, args.scale, args.name)
    except Exception as e:
        print(f"\n❌ 脚本报错了：")
        traceback.print_exc()