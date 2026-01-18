import numpy as np
import os
import mph
import jpype
import traceback

# ---------------------- 1. 翼型参数定义 ----------------------
class ThetaParameters:
    def __init__(self, Tt=0.75, Ts=1.0, Ta=0.02, Tad=0.5, Twa=0.4, Tb=0.12):
        self.Tt = Tt    # 垂直间距因子
        self.Ts = Ts    # 水平间距因子
        self.Ta = Ta    # 弯度参数
        self.Tad = Tad  # 错列位移
        self.Twa = Twa  # 最大弯度位置
        self.Tb = Tb    # 厚度参数

def generate_airfoil_coords(x_center, y_center, chord, m, p, t):
    """生成 NACA 4 位数翼型坐标序列"""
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

# ---------------------- 2. 核心建模函数 ----------------------
def run_conjugate_heat_transfer_simulation():
    model_name = "naca_conjugate_thermal.mph"
    params = ThetaParameters(Ta=0.02, Tb=0.12)
    
    # 【核心配置】缩小尺度以确保层流收敛 (弦长 1cm)
    scale = 0.01 
    
    print("🚀 启动 COMSOL 引擎...")
    client = mph.start()
    model = client.create('ConjugateHeatTransferModel')
    pymodel = model.java 
    
    jint = jpype.java.lang.Integer
    chord = scale
    W, H = 30 * scale, 15 * scale
    X0, Y0 = -5 * scale, -7.5 * scale

    # --- 第一步：几何构建 ---
    print("📦 步骤 1: 构建几何 (实心分区模式)...")
    comp1 = pymodel.component().create('comp1', True)
    geom1 = comp1.geom().create('geom1', 2)
    
    # 使用 Polygon 直接生成实心域，避免转换错误
    num_rows, num_cols = 3, 8
    for j in range(num_rows):
        for i in range(num_cols):
            x_off = i * (params.Ts+1)*scale + (j%2!=0)*(params.Tad*scale)
            y_offset = (j - (num_rows-1)/2) * (params.Tt*scale)
            coords = generate_airfoil_coords(x_off, y_offset, chord, params.Ta*scale, params.Twa, params.Tb*scale)
            
            tag = f'poly_{j}_{i}'
            pol = geom1.feature().create(tag, 'Polygon')
            pol.set('source', 'table')
            pol.set('table', coords.tolist())
            pol.set('type', 'solid') 
    
    geom1.feature().create('rect1', 'Rectangle').set('size', [W, H]).set('pos', [X0, Y0])
    geom1.run('fin')

    # --- 第二步：定义选择器 ---
    print("🎯 步骤 2: 定义区域选择器 (固体 vs 流体)...")
    sel_solid_dom = comp1.selection().create('sel_solid_dom', 'Box')
    sel_solid_dom.set('entitydim', jint(2))
    sel_solid_dom.set('xmin', X0 + 0.01*scale); sel_solid_dom.set('xmax', X0 + W - 0.01*scale)
    
    sel_fluid_dom = comp1.selection().create('sel_fluid_dom', 'Complement')
    sel_fluid_dom.set('input', ['sel_solid_dom'])

    sel_in = comp1.selection().create('sel_inlet', 'Box')
    sel_in.set('entitydim', jint(1))
    sel_in.set('xmin', X0 - 0.1*scale); sel_in.set('xmax', X0 + 0.1*scale)
    
    sel_out = comp1.selection().create('sel_outlet', 'Box')
    sel_out.set('entitydim', jint(1))
    sel_out.set('xmin', X0 + W - 0.1*scale); sel_out.set('xmax', X0 + W + 0.1*scale)

    # --- 第三步：材料配置 ---
    print("💎 步骤 3: 分配材料属性 (空气与铝)...")
    mat_air = comp1.material().create('mat_air', 'Common')
    mat_air.label('Air')
    mat_air.selection().named('sel_fluid_dom')
    mat_air.propertyGroup('def').set('dynamicviscosity', '1.8e-5[Pa*s]')
    mat_air.propertyGroup('def').set('density', '1.2[kg/m^3]')
    mat_air.propertyGroup('def').set('thermalconductivity', '0.026[W/(m*K)]')
    mat_air.propertyGroup('def').set('heatcapacity', '1005[J/(kg*K)]')

    mat_alum = comp1.material().create('mat_alum', 'Common')
    mat_alum.label('Aluminum')
    mat_alum.selection().named('sel_solid_dom')
    mat_alum.propertyGroup('def').set('thermalconductivity', '238[W/(m*K)]')
    mat_alum.propertyGroup('def').set('density', '2700[kg/m^3]')
    mat_alum.propertyGroup('def').set('heatcapacity', '900[J/(kg*K)]')

    # --- 第四步：物理场配置 ---
    print("🌡️ 步骤 4: 配置物理场与伪瞬态...")
    ht = comp1.physics().create('ht', 'HeatTransferInSolidsAndFluids', 'geom1')
    ht.selection().all()
    
    hs1 = ht.create('hs_internal', 'HeatSource', jint(2))
    hs1.selection().named('sel_solid_dom')
    hs1.set('Q0', '5e7[W/m^3]') # 体积发热功率

    spf = comp1.physics().create('spf', 'LaminarFlow', 'geom1')
    spf.selection().named('sel_fluid_dom')
    spf.prop('AdvancedSettingProperty').set('UsePseudoTime', '1') # 开启伪瞬态增强稳定性
    
    print("🔧 优化初值与边界...")
    spf.feature('init1').set('u', ['1[m/s]', '0', '0'])
    
    # 容错设置温度初值
    for t_param in ['T0', 'T', 'Tinit']:
        try:
            ht.feature('init1').set(t_param, '300[K]')
            break
        except: continue

    inlet = spf.create('inl_main', 'Inlet', jint(1))
    inlet.selection().named('sel_inlet')
    for u_param in ['U0in', 'U0']:
        try:
            inlet.set(u_param, '1[m/s]')
            break
        except: continue
    
    spf.create('out_main', 'Outlet', jint(1)).selection().named('sel_outlet')

    # --- 第五步：多物理场耦合 ---
    print("🔗 步骤 5: 建立非等温流耦合...")
    nitf = comp1.multiphysics().create('nitf_coupling', 'NonIsothermalFlow', jint(2))
    nitf.set('Fluid_physics', 'spf')
    nitf.set('Heat_physics', 'ht')

    # --- 第六步：求解器高级配置 ---
    print("⏳ 步骤 6: 配置鲁棒求解器并计算...")
    mesh1 = comp1.mesh().create('mesh1', 'geom1')
    try:
        mesh1.feature('size').set('hauto', jint(3)) # Finer 网格
    except: pass
    mesh1.run()
    
    std = pymodel.study().create('std1')
    std.create('stat', 'Stationary')
    
    std.showAutoSequences('all')
    sol = pymodel.sol('sol1')
    s1 = sol.feature('s1')
    
    if 'seg1' not in list(s1.feature().tags()):
        seg = s1.feature().create('seg1', 'Segregated')
    else:
        seg = s1.feature('seg1')
    
    # 自动尝试设置最大迭代次数
    for iter_name in ['segmaxiter', 'niter', 'maxiter']:
        try:
            seg.set(iter_name, jint(200)) 
            break
        except: continue
    
    # 分离式求解器阻尼设置
    for feat_tag in seg.feature().tags():
        feat = seg.feature(feat_tag)
        tag_str = str(feat_tag)
        if 'ss1' in tag_str: # 速度压力步
            try: feat.set('damp', 0.5)
            except: pass
        elif 'ss2' in tag_str: # 温度组
            try: feat.set('damp', 0.8)
            except: pass
    
    # --- 关键改进：捕获错误并强制保存模型 ---
    save_path = os.path.abspath(model_name)
    print(f"🎬 开始求解，模型路径: {save_path}")
    
    try:
        sol.runAll()
        print("✅ 求解成功！")
    except Exception:
        print("\n⚠️ 求解器遇到问题（可能是不收敛）。")
        print("⚙️ 正在保存当前状态以便在 COMSOL Desktop 中查看...")
    finally:
        # 无论成功还是失败，都执行保存操作
        model.save(save_path)
        print(f"📁 文件已保存至: {save_path}")
        print("💡 请打开 COMSOL 软件，加载该文件，点击‘求解器日志’查看不收敛原因。")

if __name__ == "__main__":
    try:
        run_conjugate_heat_transfer_simulation()
    except Exception as e:
        print("\n❌ 脚本运行崩溃：")
        traceback.print_exc()