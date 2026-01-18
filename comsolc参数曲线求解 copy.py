import numpy as np
import os
import mph
import jpype
import traceback
import logging

# ---------------------- 1. 六参数定义类 ----------------------
class ThetaParameters:
    def __init__(self, Tt=0.75, Ts=1.0, Ta=0.02, Tad=0.5, Twa=0.4, Tb=0.12):
        self.Tt = Tt; self.Ts = Ts; self.Tad = Tad
        self.Ta = Ta; self.Twa = Twa; self.Tb = Tb

# ---------------------- 2. 核心建模函数 ----------------------
def run_robust_solver():
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    
    model_name = "naca_robust_solved.mph"
    
    # 你的 6 参数
    params = ThetaParameters(
        Tt=0.75, Ts=1.0, Tad=0.5,
        Ta=0.02, Twa=0.4, Tb=0.12
    )
    
    scale = 0.01 
    
    print("🚀 启动 COMSOL 引擎 (稳健求解模式)...")
    client = mph.start() 
    model = client.create('Robust_NACA')
    pymodel = model.java 
    
    jint = jpype.java.lang.Integer
    JDoubleArray = jpype.JArray(jpype.JDouble)
    
    # ================= 1. 全局参数 =================
    # 【关键修改 1】大幅降低发热功率，防止热冲击发散
    # 先用 1e6 跑通，网格没问题后再改回 5e7
    Q_safe = '1e6[W/m^3]' 
    
    model.parameter('chord', f'{scale}[m]')
    model.parameter('m', str(params.Ta))   
    model.parameter('p', str(params.Twa))  
    model.parameter('th', str(params.Tb))  
    model.parameter('alpha', '0[deg]') 
    model.parameter('u_in', '1[m/s]')
    model.parameter('Q_heat', Q_safe) # 使用安全功率

    # 定义解析函数 (NACA 公式)
    func = model.java.func()
    an_yt = func.create("yt", "Analytic"); an_yt.set("expr", "th/0.2 * (0.2969*sqrt(s) - 0.1260*s - 0.3516*s^2 + 0.2843*s^3 - 0.1036*s^4)"); an_yt.set("args", ["s"])
    an_yc = func.create("yc", "Analytic"); an_yc.set("expr", "(s<p) * (m/p^2 * (2*p*s - s^2)) + (s>=p) * (m/(1-p)^2 * ((1-2*p) + 2*p*s - s^2))"); an_yc.set("args", ["s"])
    an_dyc = func.create("dyc", "Analytic"); an_dyc.set("expr", "(s<p) * (2*m/p^2 * (p-s)) + (s>=p) * (2*m/(1-p)^2 * (p-s))"); an_dyc.set("args", ["s"])
    an_theta = func.create("theta", "Analytic"); an_theta.set("expr", "atan(dyc(s))"); an_theta.set("args", ["s"])
    an_xu = func.create("xu", "Analytic"); an_xu.set("expr", "(s - yt(s)*sin(theta(s))) * chord"); an_xu.set("args", ["s"])
    an_yu = func.create("yu", "Analytic"); an_yu.set("expr", "(yc(s) + yt(s)*cos(theta(s))) * chord"); an_yu.set("args", ["s"])
    an_xl = func.create("xl", "Analytic"); an_xl.set("expr", "(s + yt(s)*sin(theta(s))) * chord"); an_xl.set("args", ["s"])
    an_yl = func.create("yl", "Analytic"); an_yl.set("expr", "(yc(s) - yt(s)*cos(theta(s))) * chord"); an_yl.set("args", ["s"])

    # ================= 2. 几何构建 =================
    print("📦 构建几何 (Parametric Curve)...")
    comp1 = pymodel.component().create('comp1', True)
    geom1 = comp1.geom().create('geom1', 2)
    
    num_rows, num_cols = 3, 8
    x_max_arr = (num_cols * (params.Ts + 1.0) + params.Tad) * scale
    y_max_arr = (num_rows * params.Tt) * scale
    W, H = x_max_arr + 15*scale, y_max_arr + 10*scale
    X0, Y0 = -5*scale, -5*scale

    for j in range(num_rows):
        for i in range(num_cols):
            stagger = (j % 2 != 0) * params.Tad * scale
            x_pos = i * (params.Ts + 1.0) * scale + stagger
            y_pos = (j - (num_rows-1)/2) * params.Tt * scale
            
            pc_up = geom1.feature().create(f'pc_up_{j}_{i}', 'ParametricCurve')
            pc_up.set('parmin', "0"); pc_up.set('parmax', "1")
            pc_up.set('coord', ['xu(s)', 'yu(s)'])
            
            pc_dn = geom1.feature().create(f'pc_dn_{j}_{i}', 'ParametricCurve')
            pc_dn.set('parmin', "0"); pc_dn.set('parmax', "1")
            pc_dn.set('coord', ['xl(s)', 'yl(s)'])
            
            csol = geom1.feature().create(f'csol_{j}_{i}', 'ConvertToSolid')
            csol.selection('input').set([f'pc_up_{j}_{i}', f'pc_dn_{j}_{i}'])
            csol.set('repairtoltype', 'relative'); csol.set('repairtol', 1e-5)
            
            rot = geom1.feature().create(f'rot_{j}_{i}', 'Rotate')
            rot.selection('input').set(f'csol_{j}_{i}')
            rot.set('rot', 'alpha'); rot.set('pos', JDoubleArray([0.0, 0.0]))
            
            mov = geom1.feature().create(f'mov_{j}_{i}', 'Move')
            mov.selection('input').set(f'rot_{j}_{i}')
            mov.set('displ', JDoubleArray([x_pos, y_pos]))

    rect = geom1.feature().create('rect1', 'Rectangle')
    rect.set('size', JDoubleArray([W, H])); rect.set('pos', JDoubleArray([X0, Y0]))
    
    geom1.run('fin')

    # ================= 3. 物理场配置 =================
    print("🎯 配置物理场...")
    sel_solid = comp1.selection().create('sel_solid', 'Box')
    sel_solid.set('entitydim', jint(2))
    sel_solid.set('xmin', -scale); sel_solid.set('xmax', x_max_arr + scale)
    sel_solid.set('ymin', Y0 + scale); sel_solid.set('ymax', Y0 + H - scale)
    
    sel_fluid = comp1.selection().create('sel_fluid', 'Complement')
    sel_fluid.set('input', ['sel_solid'])
    
    sel_in = comp1.selection().create('sel_inlet', 'Box')
    sel_in.set('entitydim', jint(1))
    sel_in.set('xmin', X0 - scale*0.1); sel_in.set('xmax', X0 + scale*0.1)
    
    sel_out = comp1.selection().create('sel_outlet', 'Box')
    sel_out.set('entitydim', jint(1))
    sel_out.set('xmin', X0 + W - scale*0.1); sel_out.set('xmax', X0 + W + scale*0.1)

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
    hs.set('Q0', 'Q_heat')

    spf = comp1.physics().create('spf', 'LaminarFlow', 'geom1')
    spf.selection().named('sel_fluid')
    spf.prop('AdvancedSettingProperty').set('UsePseudoTime', '1') # 伪瞬态必须开
    
    # 初始值与入口一致，减少启动冲击
    spf.feature('init1').set('u', ['u_in', '0', '0'])
    try: ht.feature('init1').set('T0', '300[K]')
    except: pass

    inlet = spf.create('inl1', 'Inlet', jint(1))
    inlet.selection().named('sel_inlet')
    inlet.set('U0in', 'u_in')
    
    spf.create('out1', 'Outlet', jint(1)).selection().named('sel_outlet')

    comp1.multiphysics().create('nitf1', 'NonIsothermalFlow', jint(2))

    # ================= 4. 网格与求解优化 =================
    print("⏳ 生成网格 (Finer)...")
    mesh1 = comp1.mesh().create('mesh1', 'geom1')
    # 【关键修改 2】加密网格。参数化曲线尾部很尖，粗网格必挂。
    mesh1.feature('size').set('hauto', jint(3)) # 3=Finer, 4=Fine, 5=Normal
    mesh1.run()
    
    print("⚙️ 配置高稳定性求解器...")
    std = pymodel.study().create('std1')
    std.create('stat', 'Stationary')
    std.showAutoSequences('all')
    
    sol = pymodel.sol('sol1')
    s1 = sol.feature('s1')
    
    # 确保使用分离式求解器
    if 'seg1' not in list(s1.feature().tags()):
        seg = s1.feature().create('seg1', 'Segregated')
    else:
        seg = s1.feature('seg1')
    
    # 增加最大迭代次数
    try: seg.set('segmaxiter', jint(200))
    except: pass # 不同版本兼容
    
    # 【关键修改 3】强力阻尼策略
    # 将阻尼因子设为 0.1 - 0.2，防止非线性迭代发散
    for feat_tag in seg.feature().tags():
        feat = seg.feature(feat_tag)
        tag_str = str(feat_tag)
        if 'ss1' in tag_str: # 速度/压力组
            try: 
                feat.set('damp', 0.2) # 极度保守步长
                print("   已设置速度场阻尼为 0.2")
            except: pass
        elif 'ss2' in tag_str: # 温度组
            try: feat.set('damp', 0.5)
            except: pass

    save_path = os.path.abspath(model_name)
    print(f"\n🎬 开始求解 (请耐心等待，阻尼较小收敛会慢)...")
    
    try:
        model.solve()
        print("✅ 求解成功！")
    except Exception as e:
        print(f"\n⚠️ 求解未完全收敛 (残差 > 容差)。")
        print("   原因可能是：网格在尾缘仍不够细，或热冲击仍过大。")
        print("   模型已保存，请在 COMSOL 中查看 '收敛图' 和 '错误图'。")
    finally:
        model.save(save_path)
        print(f"📁 结果已保存至: {save_path}")

if __name__ == "__main__":
    try:
        run_robust_solver()
    except Exception as e:
        print("\n❌ 脚本运行崩溃：")
        traceback.print_exc()