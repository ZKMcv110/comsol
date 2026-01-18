import numpy as np
import os
import mph
import jpype
import traceback
import logging

# ---------------------- 1. 您的六个核心参数定义 ----------------------
class ThetaParameters:
    def __init__(self, Tt=0.75, Ts=1.0, Ta=0.02, Tad=0.5, Twa=0.4, Tb=0.12):
        # --- 布局拓扑参数 ---
        self.Tt = Tt    # 垂直间距因子 (Vertical Spacing)
        self.Ts = Ts    # 水平间距因子 (Horizontal Spacing)
        self.Tad = Tad  # 错列位移因子 (Stagger Offset)
        
        # --- NACA 几何形状参数 ---
        self.Ta = Ta    # 最大弯度 (对应 NACA 参数 m)
        self.Twa = Twa  # 最大弯度位置 (对应 NACA 参数 p)
        self.Tb = Tb    # 最大厚度 (对应 NACA 参数 th)

# ---------------------- 2. 核心建模函数 ----------------------
def run_conjugate_heat_transfer_simulation():
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    
    model_name = "naca_parametric_6params.mph"
    
    # 【输入控制】在此处修改您的 6 个参数
    params = ThetaParameters(
        Tt=0.75,   # 垂直间距
        Ts=1.0,    # 水平间距
        Ta=0.02,   # 弯度 (m)
        Tad=0.5,   # 错列
        Twa=0.4,   # 弯度位置 (p)
        Tb=0.12    # 厚度 (th)
    )
    
    scale = 0.01 # 物理尺度基准 (1cm)
    
    print("🚀 正在启动 COMSOL 引擎 (6参数驱动模式)...")
    client = mph.start() 
    model = client.create('ConjugateHeatTransferModel')
    pymodel = model.java 
    
    jint = jpype.java.lang.Integer
    JDoubleArray = jpype.JArray(jpype.JDouble)
    
    # ================= 1. 将 6 参数映射到全局定义 =================
    print("🔧 正在将您的参数写入 COMSOL 全局定义...")
    
    # 1.1 几何形状参数 (映射 Ta, Twa, Tb -> m, p, th)
    model.parameter('chord', f'{scale}[m]')
    model.parameter('m', str(params.Ta))   # Ta -> m
    model.parameter('p', str(params.Twa))  # Twa -> p
    model.parameter('th', str(params.Tb))  # Tb -> th
    
    # 其他固定物理常数 (不属于变动参数)
    model.parameter('alpha', '0[deg]') # 攻角默认为 0
    model.parameter('u_in', '1[m/s]')
    model.parameter('Q_heat', '5e7[W/m^3]')

    # 1.2 定义解析函数 (完全依赖上面的全局参数)
    func = model.java.func()
    
    # 厚度分布 yt(s)
    an_yt = func.create("yt", "Analytic")
    an_yt.set("expr", "th/0.2 * (0.2969*sqrt(s) - 0.1260*s - 0.3516*s^2 + 0.2843*s^3 - 0.1036*s^4)")
    an_yt.set("args", ["s"])
    
    # 中弧线 yc(s)
    an_yc = func.create("yc", "Analytic")
    an_yc.set("expr", "(s<p) * (m/p^2 * (2*p*s - s^2)) + (s>=p) * (m/(1-p)^2 * ((1-2*p) + 2*p*s - s^2))")
    an_yc.set("args", ["s"])
    
    # 斜率 dyc/ds (用于计算法向)
    an_dyc = func.create("dyc", "Analytic")
    an_dyc.set("expr", "(s<p) * (2*m/p^2 * (p-s)) + (s>=p) * (2*m/(1-p)^2 * (p-s))")
    an_dyc.set("args", ["s"])
    
    # 角度 theta(s)
    an_theta = func.create("theta", "Analytic")
    an_theta.set("expr", "atan(dyc(s))")
    an_theta.set("args", ["s"])
    
    # 上下表面坐标公式 (xu, yu, xl, yl)
    # 注意：这里乘了 chord，意味着生成的曲线已经是真实尺寸
    an_xu = func.create("xu", "Analytic"); an_xu.set("expr", "(s - yt(s)*sin(theta(s))) * chord"); an_xu.set("args", ["s"])
    an_yu = func.create("yu", "Analytic"); an_yu.set("expr", "(yc(s) + yt(s)*cos(theta(s))) * chord"); an_yu.set("args", ["s"])
    an_xl = func.create("xl", "Analytic"); an_xl.set("expr", "(s + yt(s)*sin(theta(s))) * chord"); an_xl.set("args", ["s"])
    an_yl = func.create("yl", "Analytic"); an_yl.set("expr", "(yc(s) - yt(s)*cos(theta(s))) * chord"); an_yl.set("args", ["s"])

    # ================= 2. 几何构建 (利用 Tt, Ts, Tad) =================
    print("📦 步骤 1: 构建几何 (基于布局参数 Tt, Ts, Tad)...")
    comp1 = pymodel.component().create('comp1', True)
    geom1 = comp1.geom().create('geom1', 2)
    
    num_rows, num_cols = 3, 8
    
    # 计算风道尺寸 (基于阵列最大范围)
    x_max_arr = (num_cols * (params.Ts + 1.0) + params.Tad) * scale
    y_max_arr = (num_rows * params.Tt) * scale
    
    W_rect, H_rect = x_max_arr + 15*scale, y_max_arr + 10*scale
    X0, Y0 = -5*scale, -5*scale

    # 循环生成阵列
    for j in range(num_rows):
        for i in range(num_cols):
            # --- 核心布局逻辑 ---
            # 使用 Ts, Tt, Tad 计算每个翼型的平移位置
            stagger = (j % 2 != 0) * params.Tad * scale
            x_pos = i * (params.Ts + 1.0) * scale + stagger
            y_pos = (j - (num_rows-1)/2) * params.Tt * scale
            
            # --- 构建参数化曲线 (形状由全局参数 m, p, th 控制) ---
            
            # 1. 上表面
            pc_up = geom1.feature().create(f'pc_up_{j}_{i}', 'ParametricCurve')
            # 修复：使用字符串 "0" 和 "1" 避免整数类型歧义
            pc_up.set('parmin', "0"); pc_up.set('parmax', "1")
            # 修复：删除不支持的 'pname' 属性，COMSOL 默认使用 's'
            pc_up.set('coord', ['xu(s)', 'yu(s)'])
            
            # 2. 下表面
            pc_dn = geom1.feature().create(f'pc_dn_{j}_{i}', 'ParametricCurve')
            # 修复：使用字符串 "0" 和 "1" 避免整数类型歧义
            pc_dn.set('parmin', "0"); pc_dn.set('parmax', "1")
            # 修复：删除不支持的 'pname' 属性
            pc_dn.set('coord', ['xl(s)', 'yl(s)'])
            
            # 3. 缝合为实体
            csol = geom1.feature().create(f'csol_{j}_{i}', 'ConvertToSolid')
            csol.selection('input').set([f'pc_up_{j}_{i}', f'pc_dn_{j}_{i}'])
            csol.set('repairtoltype', 'relative'); csol.set('repairtol', 1e-5)
            
            # 4. 旋转 (虽然 alpha 固定为0，但保留结构)
            rot = geom1.feature().create(f'rot_{j}_{i}', 'Rotate')
            rot.selection('input').set(f'csol_{j}_{i}')
            rot.set('rot', 'alpha')
            rot.set('pos', JDoubleArray([0.0, 0.0]))
            
            # 5. 平移 (应用布局位置)
            mov = geom1.feature().create(f'mov_{j}_{i}', 'Move')
            mov.selection('input').set(f'rot_{j}_{i}')
            mov.set('displ', JDoubleArray([x_pos, y_pos]))

    # 背景风道
    rect = geom1.feature().create('rect1', 'Rectangle')
    rect.set('size', JDoubleArray([W_rect, H_rect]))
    rect.set('pos', JDoubleArray([X0, Y0]))
    
    print("   执行几何联合 (Form Union)...")
    geom1.run('fin')

    # ================= 3. 物理场配置 (标准共轭传热) =================
    print("🎯 步骤 2: 配置物理场...")
    
    # 自动框选固体域 (翼型)
    sel_solid = comp1.selection().create('sel_solid', 'Box')
    sel_solid.set('entitydim', jint(2))
    sel_solid.set('xmin', -scale)
    sel_solid.set('xmax', x_max_arr + scale)
    sel_solid.set('ymin', Y0 + scale)
    sel_solid.set('ymax', Y0 + H_rect - scale)
    
    sel_fluid = comp1.selection().create('sel_fluid', 'Complement')
    sel_fluid.set('input', ['sel_solid'])
    
    # 边界条件
    sel_in = comp1.selection().create('sel_inlet', 'Box')
    sel_in.set('entitydim', jint(1))
    sel_in.set('xmin', X0 - scale*0.1); sel_in.set('xmax', X0 + scale*0.1)
    
    sel_out = comp1.selection().create('sel_outlet', 'Box')
    sel_out.set('entitydim', jint(1))
    sel_out.set('xmin', X0 + W_rect - scale*0.1); sel_out.set('xmax', X0 + W_rect + scale*0.1)

    # 材料定义
    mat_air = comp1.material().create('mat_air', 'Common')
    mat_air.label('Air')
    mat_air.selection().named('sel_fluid')
    mat_air.propertyGroup('def').set('density', '1.2')
    mat_air.propertyGroup('def').set('dynamicviscosity', '1.8e-5')
    mat_air.propertyGroup('def').set('thermalconductivity', '0.026')
    mat_air.propertyGroup('def').set('heatcapacity', '1005')

    mat_alum = comp1.material().create('mat_alum', 'Common')
    mat_alum.label('Aluminum')
    mat_alum.selection().named('sel_solid')
    mat_alum.propertyGroup('def').set('density', '2700')
    mat_alum.propertyGroup('def').set('thermalconductivity', '238')
    mat_alum.propertyGroup('def').set('heatcapacity', '900')

    # 物理场接口
    ht = comp1.physics().create('ht', 'HeatTransferInSolidsAndFluids', 'geom1')
    ht.selection().all()
    hs = ht.create('hs1', 'HeatSource', jint(2))
    hs.selection().named('sel_solid')
    hs.set('Q0', 'Q_heat')

    spf = comp1.physics().create('spf', 'LaminarFlow', 'geom1')
    spf.selection().named('sel_fluid')
    spf.prop('AdvancedSettingProperty').set('UsePseudoTime', '1') 
    
    spf.feature('init1').set('u', ['u_in', '0', '0'])
    try: ht.feature('init1').set('T0', '300[K]')
    except: pass

    inlet = spf.create('inl1', 'Inlet', jint(1))
    inlet.selection().named('sel_inlet')
    inlet.set('U0in', 'u_in')
    
    spf.create('out1', 'Outlet', jint(1)).selection().named('sel_outlet')

    nitf = comp1.multiphysics().create('nitf_coupling', 'NonIsothermalFlow', jint(2))
    nitf.set('Fluid_physics', 'spf')
    nitf.set('Heat_physics', 'ht')

    # ================= 4. 网格与保存 =================
    print("⏳ 步骤 3: 生成网格 (Normal)...")
    mesh1 = comp1.mesh().create('mesh1', 'geom1')
    try:
        mesh1.feature('size').set('hauto', jint(5)) # Normal
    except: pass
    mesh1.run()
    
    std = pymodel.study().create('std1')
    std.create('stat', 'Stationary')
    std.showAutoSequences('all')
    
    save_path = os.path.abspath(model_name)
    print(f"\n💾 正在保存模型至: {save_path}")
    print(f"   (使用了您的 6 参数: Tt={params.Tt}, Ts={params.Ts}, Tad={params.Tad}, Ta={params.Ta}, Twa={params.Twa}, Tb={params.Tb})")
    
    model.save(save_path)
    print(f"✅ 文件已保存。")

if __name__ == "__main__":
    try:
        run_conjugate_heat_transfer_simulation()
    except Exception as e:
        print("\n❌ 脚本运行崩溃：")
        traceback.print_exc()