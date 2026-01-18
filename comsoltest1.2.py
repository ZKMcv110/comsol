import mph
import numpy as np
import os
import jpype
import traceback

# ================= 1. 单次运行配置 =================
OUTPUT_DIR = "naca_single_test"
MODEL_NAME = "naca_single_result.mph"

# 这里定义一组固定的“标准参数” (NACA 2412)
TEST_PARAMS = {
    # --- 布局参数 ---
    'Tt':  0.75,   # 垂直间距
    'Ts':  1.0,    # 水平间距
    'Tad': 0.5,    # 错列位移
    
    # --- 几何参数 (NACA 2412) ---
    'Ta':  0.02,   # 弯度 (m=0.02)
    'Twa': 0.4,    # 弯度位置 (p=0.4)
    'Tb':  0.12,   # 厚度 (t=0.12)
    
    # --- 物理条件 ---
    'alpha': 0,    # 【修改】攻角设为 0 度 (水平放置)，除非你想研究扰流效果
    'u_in': 1.0,   # 1 m/s
    'Q_heat': 5e7  # 发热功率
}
# ==================================================

def generate_naca_coords(chord, m, p, t, n_points=101):
    """ 生成 NACA 4位数翼型的高精度坐标 """
    beta = np.linspace(0, np.pi, n_points)
    s_norm = 0.5 * (1 - np.cos(beta)) 
    
    t = max(0.01, t) 
    yt = (t/0.2) * (0.2969*np.sqrt(s_norm) - 0.1260*s_norm - 0.3516*s_norm**2 + 0.2843*s_norm**3 - 0.1036*s_norm**4)
    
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

def run_simulation():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print("🚀 启动 COMSOL 引擎...")
    client = mph.start()
    print("🔨 创建模型对象...")
    model = client.create("SingleRunModel")
    pymodel = model.java
    jint = jpype.java.lang.Integer
    JDoubleArray = jpype.JArray(jpype.JDouble)
    JDoubleMatrix = jpype.JArray(jpype.JDouble, 2)

    scale = 0.01 
    chord = scale
    
    # 解包参数
    p = TEST_PARAMS
    print(f"📋 当前测试参数: NACA {int(p['Ta']*100)}{int(p['Twa']*10)}{int(p['Tb']*100)}")
    print(f"   布局: Tt={p['Tt']}, Ts={p['Ts']}, Tad={p['Tad']}")
    print(f"   攻角: {p['alpha']} deg (影响旋转)")

    # 1. 几何构建
    comp1 = pymodel.component().create('comp1', True)
    geom1 = comp1.geom().create('geom1', 2)
    
    num_rows, num_cols = 3, 6
    all_x, all_y = [], []
    
    print("   生成翼型阵列...")
    for j in range(num_rows):
        for i in range(num_cols):
            tag = f'wing_{j}_{i}'
            stagger = (j % 2 != 0) * p['Tad'] * scale
            x_pos = i * (p['Ts'] + 1.0) * scale + stagger
            y_pos = (j - (num_rows-1)/2) * p['Tt'] * scale
            
            coords = generate_naca_coords(chord, p['Ta'], p['Twa'], p['Tb'])
            
            pol = geom1.feature().create(tag, 'Polygon')
            pol.set('source', 'table')
            pol.set('table', JDoubleMatrix(coords.tolist()))
            pol.set('type', 'solid')
            
            # 旋转特征：如果 alpha=0，这步相当于没做，但保留结构以便后续扩展
            rot = geom1.feature().create('rot_'+tag, 'Rotate')
            rot.selection('input').set(tag)
            rot.set('rot', str(p['alpha']))
            rot.set('pos', JDoubleArray([0.0, 0.0]))
            
            mov = geom1.feature().create('mov_'+tag, 'Move')
            mov.selection('input').set('rot_'+tag)
            mov.set('displ', JDoubleArray([x_pos, y_pos]))
            
            all_x.append(x_pos); all_y.append(y_pos)

    # 风道
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    margin = 5 * scale
    
    W_rect = (max_x - min_x) + 15 * scale
    H_rect = (max_y - min_y) + 2 * margin
    X_rect = min_x - 5 * scale
    Y_rect = min_y - margin
    
    rect = geom1.feature().create('rect1', 'Rectangle')
    rect.set('size', JDoubleArray([W_rect, H_rect]))
    rect.set('pos', JDoubleArray([X_rect, Y_rect]))
    
    geom1.run('fin')

    # 2. 物理场
    print("   配置物理场...")
    sel_solid = comp1.selection().create('sel_solid', 'Box')
    sel_solid.set('entitydim', jint(2))
    sel_solid.set('xmin', min_x - scale); sel_solid.set('xmax', max_x + scale)
    sel_solid.set('ymin', min_y - scale); sel_solid.set('ymax', max_y + scale)
    
    sel_fluid = comp1.selection().create('sel_fluid', 'Complement')
    sel_fluid.set('input', ['sel_solid'])
    
    # 边界
    sel_in = comp1.selection().create('sel_in', 'Box')
    sel_in.set('entitydim', jint(1))
    sel_in.set('xmin', X_rect - scale*0.1); sel_in.set('xmax', X_rect + scale*0.1)
    sel_out = comp1.selection().create('sel_out', 'Box')
    sel_out.set('entitydim', jint(1))
    sel_out.set('xmin', X_rect + W_rect - scale*0.1); sel_out.set('xmax', X_rect + W_rect + scale*0.1)

    # 材料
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

    # 接口
    ht = comp1.physics().create('ht', 'HeatTransferInSolidsAndFluids', 'geom1')
    ht.selection().all()
    hs = ht.create('hs1', 'HeatSource', jint(2))
    hs.selection().named('sel_solid')
    hs.set('Q0', str(p['Q_heat']))
    try: ht.feature('init1').set('T0', '300[K]')
    except: pass

    spf = comp1.physics().create('spf', 'LaminarFlow', 'geom1')
    spf.selection().named('sel_fluid')
    spf.prop('AdvancedSettingProperty').set('UsePseudoTime', '1')
    spf.feature('init1').set('u', [f"{p['u_in']}", '0', '0'])
    
    inl = spf.create('inl1', 'Inlet', jint(1))
    inl.selection().named('sel_in')
    inl.set('U0in', str(p['u_in']))
    spf.create('out1', 'Outlet', jint(1)).selection().named('sel_out')

    comp1.multiphysics().create('nitf1', 'NonIsothermalFlow', jint(2))

    # 3. 求解
    print("🕸️ 生成网格 (Normal)...")
    mesh = comp1.mesh().create('mesh1', 'geom1')
    mesh.feature('size').set('hauto', jint(4))
    mesh.run()
    
    std = pymodel.study().create('std1')
    std.create('stat', 'Stationary')
    
    print("⏳ 开始求解 (这可能需要 30-60 秒)...")
    model.solve()
    print("✅ 求解成功！")

    # 4. 导出结果
    print("📷 正在导出结果云图...")
    res = model.result()
    
    # 速度场
    res.create("pg_vel", "PlotGroup2D")
    res("pg_vel").set("data", "dset1")
    res("pg_vel").feature().create("surf_v", "Surface")
    res("pg_vel").feature("surf_v").set("expr", "spf.U")
    res("pg_vel").feature("surf_v").set("rangecolormin", "0")
    res("pg_vel").feature("surf_v").set("rangecolormax", "3.0")
    res("pg_vel").feature("surf_v").set("resolution", "normal") 

    # 温度场
    res.create("pg_temp", "PlotGroup2D")
    res("pg_temp").set("data", "dset1")
    res("pg_temp").feature().create("surf_t", "Surface")
    res("pg_temp").feature("surf_t").set("expr", "T")
    res("pg_temp").feature("surf_t").set("rangecolormin", "295") 
    res("pg_temp").feature("surf_t").set("rangecolormax", "350")

    # 导出
    for tag, fname in [("pg_vel", "velocity.png"), ("pg_temp", "temperature.png")]:
        exp = res.export().create("img_"+tag, "Image")
        exp.set("sourceobject", tag)
        exp.set("filename", os.path.join(OUTPUT_DIR, fname))
        exp.set("size", "manual")
        exp.set("unit", "px")
        exp.set("height", "512") # 单次测试可以用更高分辨率
        exp.set("width", "512")
        exp.run()

    # 保存模型
    save_path = os.path.join(OUTPUT_DIR, MODEL_NAME)
    model.save(save_path)
    print(f"💾 模型文件已保存至: {os.path.abspath(save_path)}")
    print(f"🖼️ 图片已保存至: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    try:
        run_simulation()
    except Exception as e:
        print("\n❌ 运行出错：")
        traceback.print_exc()