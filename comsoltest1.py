import mph
import numpy as np
import os
import json
import traceback
import jpype
import logging

# ================= 配置区域 =================
OUTPUT_DATASET_DIR = "naca_dnn_dataset_6params" # 修改输出目录名以示区分
NUM_SAMPLES = 50  # 生成样本数量
IMAGE_RES = (256, 256)  # 图片分辨率

# 【核心】你的 6 个参数空间 (Min, Max)
# 神经网络将学习这 6 个变量对结果的影响
PARAM_RANGE = {
    # --- 拓扑布局参数 ---
    'Tt':  (0.5, 1.2),    # 垂直间距因子 (Vertical spacing)
    'Ts':  (0.8, 2.0),    # 水平间距因子 (Horizontal spacing)
    'Tad': (0.0, 0.8),    # 错列位移因子 (Stagger/Shift)
    
    # --- 翼型几何参数 ---
    'Ta':  (0.01, 0.06),  # 最大弯度 (NACA m)
    'Twa': (0.3, 0.5),    # 最大弯度位置 (NACA p)
    'Tb':  (0.08, 0.15)   # 最大厚度 (NACA t/th)
}

# 固定物理条件 (控制变量法)
FIXED_PARAMS = {
    'alpha': 0,       # 攻角固定为 0 度
    'u_in': 1.0,      # 入口流速 1 m/s
    'Q_heat': 5e7     # 发热功率
}
# ===========================================

def generate_naca_coords(chord, m, p, t, n_points=101):
    """ 生成 NACA 4位数翼型的高精度坐标 """
    beta = np.linspace(0, np.pi, n_points)
    s_norm = 0.5 * (1 - np.cos(beta)) 
    
    t = max(0.01, t) 
    
    yt = (t/0.2) * (0.2969*np.sqrt(s_norm) - 0.1260*s_norm - 0.3516*s_norm**2 + 0.2843*s_norm**3 - 0.1036*s_norm**4)
    
    # 防止 p 为 0 或 1 导致除零错误
    if p < 1e-6: p = 0.1
    if p > 1 - 1e-6: p = 0.9

    yc = np.where(s_norm < p, 
                  (m/p**2)*(2*p*s_norm - s_norm**2), 
                  (m/(1-p)**2)*((1-2*p) + 2*p*s_norm - s_norm**2))
    
    dyc_dx = np.where(s_norm < p, 
                     (2*m/p**2)*(p-s_norm), 
                     (2*m/(1-p)**2)*(p-s_norm))
    
    theta = np.arctan(dyc_dx)
    
    xu = (s_norm - yt * np.sin(theta)) * chord
    yu = (yc + yt * np.cos(theta)) * chord
    xl = (s_norm + yt * np.sin(theta)) * chord
    yl = (yc - yt * np.cos(theta)) * chord
    
    coords = np.vstack([np.append(xu, xl[::-1]), np.append(yu, yl[::-1])]).T
    return coords

def build_and_solve_sample(client, params, sample_path):
    name = "temp_model"
    model = client.create(name)
    pymodel = model.java
    jint = jpype.java.lang.Integer
    JDoubleArray = jpype.JArray(jpype.JDouble)
    JDoubleMatrix = jpype.JArray(jpype.JDouble, 2)

    scale = 0.01 
    chord = scale
    
    # 1. 映射参数：你的 6 参数 -> 物理/几何含义
    # 布局
    Tt = params['Tt']
    Ts = params['Ts']
    Tad = params['Tad']
    # 几何 (映射到 NACA 标准变量)
    m = params['Ta']   # Camber
    p = params['Twa']  # Position
    th = params['Tb']  # Thickness

    # 获取固定物理参数
    alpha = FIXED_PARAMS['alpha']
    u_in = FIXED_PARAMS['u_in']
    Q_val = FIXED_PARAMS['Q_heat']

    # 2. 几何构建
    comp1 = pymodel.component().create('comp1', True)
    geom1 = comp1.geom().create('geom1', 2)
    
    num_rows, num_cols = 3, 6
    
    all_x, all_y = [], []
    
    for j in range(num_rows):
        for i in range(num_cols):
            tag = f'wing_{j}_{i}'
            
            # --- 拓扑布局核心逻辑 (使用 Ts, Tt, Tad) ---
            # 奇偶行错列逻辑
            stagger_offset = (j % 2 != 0) * Tad * scale
            x_pos = i * (Ts + 1.0) * scale + stagger_offset
            y_pos = (j - (num_rows-1)/2) * Tt * scale
            
            # 生成坐标
            coords = generate_naca_coords(chord, m, p, th)
            
            # 创建实体
            pol = geom1.feature().create(tag, 'Polygon')
            pol.set('source', 'table')
            pol.set('table', JDoubleMatrix(coords.tolist()))
            pol.set('type', 'solid')
            
            # 旋转 (攻角)
            rot = geom1.feature().create('rot_'+tag, 'Rotate')
            rot.selection('input').set(tag)
            rot.set('rot', str(alpha))
            rot.set('pos', JDoubleArray([0.0, 0.0]))
            
            # 平移 (布局)
            mov = geom1.feature().create('mov_'+tag, 'Move')
            mov.selection('input').set('rot_'+tag)
            mov.set('displ', JDoubleArray([x_pos, y_pos]))
            
            all_x.append(x_pos); all_y.append(y_pos)

    # 智能计算风道包围盒
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    
    margin_x_in = 5 * scale
    margin_x_out = 10 * scale
    margin_y = 5 * scale
    
    W_rect = (max_x - min_x) + margin_x_in + margin_x_out
    H_rect = (max_y - min_y) + 2 * margin_y
    X_rect = min_x - margin_x_in
    Y_rect = min_y - margin_y
    
    rect = geom1.feature().create('rect1', 'Rectangle')
    rect.set('size', JDoubleArray([W_rect, H_rect]))
    rect.set('pos', JDoubleArray([X_rect, Y_rect]))
    
    geom1.run('fin')

    # 3. 物理场配置
    sel_solid = comp1.selection().create('sel_solid', 'Box')
    sel_solid.set('entitydim', jint(2))
    sel_solid.set('xmin', min_x - scale); sel_solid.set('xmax', max_x + scale)
    sel_solid.set('ymin', min_y - scale); sel_solid.set('ymax', max_y + scale)
    
    sel_fluid = comp1.selection().create('sel_fluid', 'Complement')
    sel_fluid.set('input', ['sel_solid'])
    
    sel_in = comp1.selection().create('sel_in', 'Box')
    sel_in.set('entitydim', jint(1))
    sel_in.set('xmin', X_rect - scale*0.1); sel_in.set('xmax', X_rect + scale*0.1)
    
    sel_out = comp1.selection().create('sel_out', 'Box')
    sel_out.set('entitydim', jint(1))
    sel_out.set('xmin', X_rect + W_rect - scale*0.1); sel_out.set('xmax', X_rect + W_rect + scale*0.1)

    mat_air = comp1.material().create('mat_air', 'Common')
    mat_air.selection().named('sel_fluid')
    mat_air.propertyGroup('def').set('density', '1.2')
    mat_air.propertyGroup('def').set('dynamicviscosity', '1.8e-5')
    mat_air.propertyGroup('def').set('thermalconductivity', '0.026')
    mat_air.propertyGroup('def').set('heatcapacity', '1005')

    mat_alum = comp1.material().create('mat_alum', 'Common')
    mat_alum.selection().named('sel_solid')
    mat_alum.propertyGroup('def').set('density', '2700')
    mat_alum.propertyGroup('def').set('thermalconductivity', '238')
    mat_alum.propertyGroup('def').set('heatcapacity', '900')

    ht = comp1.physics().create('ht', 'HeatTransferInSolidsAndFluids', 'geom1')
    ht.selection().all()
    hs = ht.create('hs1', 'HeatSource', jint(2))
    hs.selection().named('sel_solid')
    hs.set('Q0', str(Q_val))
    try: ht.feature('init1').set('T0', '300[K]')
    except: pass

    spf = comp1.physics().create('spf', 'LaminarFlow', 'geom1')
    spf.selection().named('sel_fluid')
    spf.prop('AdvancedSettingProperty').set('UsePseudoTime', '1')
    spf.feature('init1').set('u', [f'{u_in}', '0', '0'])
    
    inl = spf.create('inl1', 'Inlet', jint(1))
    inl.selection().named('sel_in')
    inl.set('U0in', str(u_in))
    spf.create('out1', 'Outlet', jint(1)).selection().named('sel_out')

    comp1.multiphysics().create('nitf1', 'NonIsothermalFlow', jint(2))

    # 4. 求解
    mesh = comp1.mesh().create('mesh1', 'geom1')
    mesh.feature('size').set('hauto', jint(4)) # 4=Normal
    mesh.run()
    
    std = pymodel.study().create('std1')
    std.create('stat', 'Stationary')
    model.solve()

    # 5. 结果导出 (固定量程，确保数据一致性)
    res = model.result()
    
    # 速度场 (V)
    res.create("pg_vel", "PlotGroup2D")
    res("pg_vel").set("data", "dset1")
    res("pg_vel").feature().create("surf_v", "Surface")
    res("pg_vel").feature("surf_v").set("expr", "spf.U")
    res("pg_vel").feature("surf_v").set("rangecolormin", "0")
    res("pg_vel").feature("surf_v").set("rangecolormax", "3.0") # 根据u_in调整最大值
    res("pg_vel").feature("surf_v").set("resolution", "normal") 

    # 温度场 (T)
    res.create("pg_temp", "PlotGroup2D")
    res("pg_temp").set("data", "dset1")
    res("pg_temp").feature().create("surf_t", "Surface")
    res("pg_temp").feature("surf_t").set("expr", "T")
    res("pg_temp").feature("surf_t").set("rangecolormin", "295") 
    res("pg_temp").feature("surf_t").set("rangecolormax", "350") # 关注温升区域

    # 压力场 (P)
    res.create("pg_pres", "PlotGroup2D")
    res("pg_pres").set("data", "dset1")
    res("pg_pres").feature().create("surf_p", "Surface")
    res("pg_pres").feature("surf_p").set("expr", "p")
    # 压力一般很难固定量程，可以不设或者根据经验设

    # 导出
    for plot_tag, filename in [("pg_vel", "velocity.png"), ("pg_temp", "temperature.png"), ("pg_pres", "pressure.png")]:
        exp = res.export().create("img_"+plot_tag, "Image")
        exp.set("sourceobject", plot_tag)
        exp.set("filename", os.path.join(sample_path, filename))
        exp.set("size", "manual")
        exp.set("unit", "px")
        exp.set("height", str(IMAGE_RES[0]))
        exp.set("width", str(IMAGE_RES[1]))
        exp.set("legend", False)
        exp.set("title", False)
        exp.set("fontsize", "0")
        exp.run()

    client.remove(model)

def main():
    if not os.path.exists(OUTPUT_DATASET_DIR):
        os.makedirs(OUTPUT_DATASET_DIR)
        
    print("🚀 启动 COMSOL 客户端 (6参数数据集生成模式)...")
    client = mph.start(cores=4)

    print(f"🎯 目标: 生成 {NUM_SAMPLES} 组拓扑布局数据")
    print(f"📋 参数空间: {list(PARAM_RANGE.keys())}")
    
    for i in range(NUM_SAMPLES):
        sample_id = f"sample_{i:04d}"
        sample_path = os.path.join(OUTPUT_DATASET_DIR, sample_id)
        if not os.path.exists(sample_path):
            os.makedirs(sample_path)
        
        # 1. 采样 6 个参数
        params = {}
        for k, v in PARAM_RANGE.items():
            params[k] = np.random.uniform(v[0], v[1])
        
        # 保存输入向量 X
        with open(os.path.join(sample_path, "labels.json"), "w") as f:
            json.dump(params, f, indent=4)
            
        print(f"\nProcessing {sample_id} | Tt:{params['Tt']:.2f}, Ts:{params['Ts']:.2f}, Tad:{params['Tad']:.2f}")
        
        try:
            # 2. 生成输出图像 Y
            build_and_solve_sample(client, params, sample_path)
            print(f"✅ {sample_id} 完成")
        except Exception as e:
            print(f"❌ {sample_id} 失败: {str(e)}")
            continue

    print("\n🎉 数据集生成完毕！")

if __name__ == "__main__":
    main()