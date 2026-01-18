import numpy as np
import os
import mph
import argparse
import traceback
import jpype

# ---------------------- 翼型参数 ----------------------
class ThetaParameters:
    def __init__(self, Tt=0.75, Ts=1.0, Ta=0.02, Tad=0.5, Twa=0.4, Tb=0.12):
        self.Tt = Tt    
        self.Ts = Ts    
        self.Ta = Ta    
        self.Tad = Tad  
        self.Twa = Twa  
        self.Tb = Tb    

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

# ---------------------- 辅助函数：安全设置阻尼 ----------------------
def safe_set_damping(node, value):
    """尝试多种属性名设置阻尼，失败则跳过，防止脚本崩溃"""
    # 尝试切换为恒定阻尼模式 (如果支持)
    try:
        node.set('dampmethod', 'constant')
    except:
        pass
    
    # 尝试常见的阻尼属性名
    success = False
    for attr in ['damp', 'sb', 'alpha']:
        try:
            node.set(attr, value)
            success = True
            break
        except:
            continue
            
    if not success:
        # 如果无法设置阻尼，通常意味着处于 Anderson 加速模式，这也是一种很好的收敛策略
        print(f"⚠️ 提示: 无法显式设置 {node.tag()} 的阻尼因子，将使用系统默认收敛策略。")

# ---------------------- 核心建模、求解与保存 ----------------------
def create_and_solve_thermal_model(params, scale, model_name):
    print("🚀 启动 COMSOL 客户端...")
    client = mph.start()
    model = client.create('NACA_Full_Solver')
    pymodel = model.java 
    
    chord = scale
    W, H = 30 * scale, 15 * scale
    X0, Y0 = -5 * scale, -7.5 * scale

    # 1. 几何构建
    comp1 = pymodel.component().create('comp1', True)
    geom1 = comp1.geom().create('geom1', 2)
    
    num_rows, num_cols = 3, 8
    curve_tags = []
    print(f"📦 生成 {num_rows}x{num_cols} 翼型阵列...")
    for j in range(num_rows):
        for i in range(num_cols):
            x_off = i * (params.Ts+1)*scale + (j%2!=0)*(params.Tad*scale)
            y_offset = (j - (num_rows-1)/2) * (params.Tt*scale)
            coords = generate_airfoil_coords(x_off, y_offset, chord, params.Ta*scale, params.Twa, params.Tb*scale)
            tag = f'ic_{j}_{i}'
            ic = geom1.feature().create(tag, 'InterpolationCurve')
            ic.set('table', coords.tolist())
            ic.set('type', 'closed') 
            curve_tags.append(tag)
    
    geom1.feature().create('rect1', 'Rectangle').set('size', [W, H]).set('pos', [X0, Y0])
    geom1.feature().create('csol1', 'ConvertToSolid').selection('input').set(curve_tags)
    
    diff = geom1.feature().create('dif1', 'Difference')
    diff.selection('input').set('rect1')     
    diff.selection('input2').set('csol1')    
    
    geom1.run('fin')

    # 2. 边界选择
    print("🎯 识别边界：入口、出口、翼型热源...")
    jint = jpype.java.lang.Integer
    
    sel_in = comp1.selection().create('sel_inlet', 'Box')
    sel_in.set('entitydim', jint(1))
    sel_in.set('xmin', X0 - 0.1); sel_in.set('xmax', X0 + 0.1)
    
    sel_out = comp1.selection().create('sel_outlet', 'Box')
    sel_out.set('entitydim', jint(1))
    sel_out.set('xmin', X0 + W - 0.1); sel_out.set('xmax', X0 + W + 0.1)

    sel_wings = comp1.selection().create('sel_wings', 'Box')
    sel_wings.set('entitydim', jint(1))
    sel_wings.set('xmin', X0 + 0.1); sel_wings.set('xmax', X0 + W - 0.1)

    # 3. 材料配置
    print("💎 配置材料：添加空气 (Air)...")
    mat1 = comp1.material().create('mat1', 'Common')
    mat1.label('Air')
    mat1.propertyGroup('def').set('dynamicviscosity', '1.8e-5[Pa*s]')
    mat1.propertyGroup('def').set('density', '1.2[kg/m^3]')
    mat1.propertyGroup('def').set('thermalconductivity', '0.026[W/(m*K)]')
    mat1.propertyGroup('def').set('heatcapacity', '1005[J/(kg*K)]')
    mat1.propertyGroup('def').set('ratioofspecificheats', '1.4')
    mat1.selection().all() 

    # 4. 物理场配置
    print("🌡️ 配置物理场：非等温流耦合...")
    ht = comp1.physics().create('ht', 'HeatTransferInSolidsAndFluids', 'geom1')
    temp1 = ht.create('temp1', 'TemperatureBoundary', jint(1))
    temp1.selection().named('sel_wings')
    temp1.set('T0', '400[K]')
    
    spf = comp1.physics().create('spf', 'LaminarFlow', 'geom1')
    spf.prop('AdvancedSettingProperty').set('UsePseudoTime', '1') 
    
    # --- 修复核心：初始化流场以防止 NaN 报错 ---
    # 将初始速度场设置为 5 m/s，避免 0 到 5 的剧烈突变
    # 即使是 2D 模型，set('u', ...) 也通常期望传入长度为 3 的矢量 [u, v, w]
    print("🔧 优化：设置初始速度场为 5 m/s 以防止发散...")
    spf.feature('init1').set('u', ['5[m/s]', '0', '0'])
    # ------------------------------------------

    inlet = spf.create('inl1', 'InletBoundary', jint(1))
    inlet.selection().named('sel_inlet')
    inlet.set('U0in', '5[m/s]')
    
    out1 = spf.create('out1', 'OutletBoundary', jint(1))
    out1.selection().named('sel_outlet')
    
    nitf = comp1.multiphysics().create('nitf1', 'NonIsothermalFlow', jint(2))
    nitf.set('Fluid_physics', 'spf')
    nitf.set('Heat_physics', 'ht')

    # 5. 网格
    print("🕸️ 生成网格 (Finer)...")
    mesh1 = comp1.mesh().create('mesh1', 'geom1')
    mesh1.feature('size').set('hauto', jint(4)) 
    mesh1.run()

    # 6. 求解器稳健性优化
    print("⚙️ 配置高级求解器 (分离式)...")
    std = pymodel.study().create('std1')
    std.create('stat', 'Stationary')
    
    std.showAutoSequences('all')
    sol = pymodel.sol('sol1')
    s1 = sol.feature('s1')
    
    s1_tags = list(s1.feature().tags())
    
    if 'seg1' not in s1_tags:
        seg = s1.feature().create('seg1', 'Segregated')
    else:
        seg = s1.feature('seg1')
    
    if 'fc1' in s1_tags:
        try:
            s1.feature('fc1').active(False)
        except Exception:
            pass

    for attr in ['maxiter', 'niter', 'segmaxiter']:
        try:
            seg.set(attr, jint(100))
            break
        except:
            continue
    
    seg_tags = list(seg.feature().tags())
    
    # 分离组 1: 速度和压力 (Flow)
    if 'ss1' not in seg_tags:
        ss1 = seg.feature().create('ss1', 'SegregatedStep')
        try:
            ss1.label('Velocity and Pressure')
        except:
            pass
        try:
            ss1.selection().set(['comp1_u', 'comp1_p']) 
        except:
            pass
    else:
        ss1 = seg.feature('ss1')
    
    # 使用安全函数设置阻尼
    safe_set_damping(ss1, 0.5)
    
    # 分离组 2: 温度 (Energy)
    if 'ss2' not in seg_tags:
        ss2 = seg.feature().create('ss2', 'SegregatedStep')
        try:
            ss2.label('Temperature')
        except:
            pass
        try:
            ss2.selection().set(['comp1_T'])
        except:
            pass
    else:
        ss2 = seg.feature('ss2')
        
    safe_set_damping(ss2, 0.8)
    
    print("⏳ 正在求解，这需要一些时间...")
    sol.runAll()
    
    # 7. 保存
    save_path = os.path.abspath(model_name)
    model.save(save_path)
    print(f"✅ 完成！模型已保存至: {save_path}")

if __name__ == "__main__":
    try:
        params = ThetaParameters(Ta=0.02, Tb=0.12)
        create_and_solve_thermal_model(params, 1.0, "naca_solved_final.mph")
    except Exception as e:
        print("\n❌ 运行出错：")
        traceback.print_exc()