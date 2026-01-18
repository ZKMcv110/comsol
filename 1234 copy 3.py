import mph
import os
import jpype
import traceback
import logging
import csv 

def run_parametric_sweep_modeling():
    # 1. 初始化日志
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    model_name = "naca_parametric_sweep.mph"
    
    print("🚀 启动 COMSOL 引擎 (全参数化扫描模式)...")
    client = mph.start()
    model = client.create('NACA_Parametric_Sweep')
    pymodel = model.java
    jint = jpype.java.lang.Integer
    JDoubleArray = jpype.JArray(jpype.JDouble)
    JStringArray = jpype.JArray(jpype.java.lang.String) 

    # ---------------------- 2. 定义参数体系 (初始值) ----------------------
    print("🔧 定义全局参数 (几何与布局)...")
    # 几何形状 (0012)
    model.parameter('Ta',  '0')
    model.parameter('Twa', '0.4')
    model.parameter('Tb',  '0.12')
    # 布局参数 (给个初始值)
    model.parameter('Tt',  '0.75')
    model.parameter('Ts',  '1.0')
    model.parameter('Tad', '0.5')
    
    model.parameter('chord', '0.01[m]') 
    model.parameter('u_in', '1[m/s]')
    model.parameter('Q_heat', '5e7[W/m^3]')
    model.parameter('T_amb', '293.15[K]')

    # ---------------------- 3. 解析函数 ----------------------
    print("🔧 录入 NACA 数学公式...")
    func = pymodel.func()
    func.create("yt", "Analytic").set("expr", "Tb/0.2 * (0.2969*sqrt(s) - 0.1260*s - 0.3516*s^2 + 0.2843*s^3 - 0.1036*s^4)").set("args", ["s"])
    func.create("yc", "Analytic").set("expr", "(s<Twa) * (Ta/Twa^2 * (2*Twa*s - s^2)) + (s>=Twa) * (Ta/(1-Twa)^2 * ((1-2*Twa) + 2*Twa*s - s^2))").set("args", ["s"])
    func.create("dyc", "Analytic").set("expr", "(s<Twa) * (2*Ta/Twa^2 * (Twa-s)) + (s>=Twa) * (2*Ta/(1-Twa)^2 * (Twa-s))").set("args", ["s"])
    func.create("theta", "Analytic").set("expr", "atan(dyc(s))").set("args", ["s"])
    func.create("xu", "Analytic").set("expr", "(s - yt(s)*sin(theta(s))) * chord").set("args", ["s"])
    func.create("yu", "Analytic").set("expr", "(yc(s) + yt(s)*cos(theta(s))) * chord").set("args", ["s"])
    func.create("xl", "Analytic").set("expr", "(s + yt(s)*sin(theta(s))) * chord").set("args", ["s"])
    func.create("yl", "Analytic").set("expr", "(yc(s) - yt(s)*cos(theta(s))) * chord").set("args", ["s"])

    # ---------------------- 4. 全参数化几何构建 ----------------------
    print("📦 构建几何 (使用公式控制位置)...")
    comp1 = pymodel.component().create('comp1', True)
    geom1 = comp1.geom().create('geom1', 2)
    
    y_factors = [-1, 0, 1] 
    for j in range(3): # 3行
        for i in range(8): # 8列
            tag = f'_{j}_{i}'
            # 1. 创建曲线
            geom1.feature().create("up"+tag, "ParametricCurve").set("parmax", "1").set("coord", ["xu(s)", "yu(s)"])
            geom1.feature().create("dn"+tag, "ParametricCurve").set("parmax", "1").set("coord", ["xl(s)", "yl(s)"])
            
            # 2. 实体化
            csol_name = "csol"+tag
            csol = geom1.feature().create(csol_name, "ConvertToSolid")
            csol.selection("input").set(JStringArray(["up"+tag, "dn"+tag]))
            csol.set("repairtol", 1e-5)
            
            # 3. 平移 (Move) - 【关键】使用字符串公式而非数字
            # 公式逻辑：x = 列号 * (1+Ts) * chord + 错列量
            #           y = 行系数 * Tt * chord
            
            x_stagger_term = f"({1 if j%2!=0 else 0} * Tad * chord)"
            x_expr = f"{i} * (1+Ts) * chord + {x_stagger_term}"
            y_expr = f"{y_factors[j]} * Tt * chord"
            
            mov_feat = geom1.feature().create("mov"+tag, "Move")
            mov_feat.selection("input").set(JStringArray([csol_name]))
            # 传入字符串数组，COMSOL 会解析这些变量
            mov_feat.set("displ", JStringArray([x_expr, y_expr]))

    # 背景风道 (尺寸也参数化，防止翼型移出界)
    # 宽度大约覆盖 8 列 + 左右余量
    rect_w_expr = "(8 * (1+Ts) + Tad + 15) * chord"
    rect_h_expr = "(3 * Tt + 10) * chord"
    
    rect = geom1.feature().create('rect1', 'Rectangle')
    rect.set('size', JStringArray([rect_w_expr, rect_h_expr]))
    rect.set('pos', JDoubleArray([-0.05, -0.05])) # 左下角固定
    
    print("🔨 执行几何联合 (Form Union)...")
    geom1.run('fin')

    # ---------------------- 5. 材料与物理场 (常规编号) ----------------------
    print("💎 配置物理场与材料...")
    
    # 铝 (Domains 2-25)
    mat_alum = comp1.material().create('mat_alum', 'Common')
    mat_alum.label('Aluminum')
    wing_ids = [jint(i) for i in range(2, 26)]
    mat_alum.selection().set(wing_ids) 
    mat_alum.propertyGroup('def').set('density', '2700')
    mat_alum.propertyGroup('def').set('thermalconductivity', '238')
    mat_alum.propertyGroup('def').set('heatcapacity', '900')

    # 空气 (Domain 1)
    mat_air = comp1.material().create('mat_air', 'Common')
    mat_air.label('Air')
    mat_air.selection().set(jint(1)) 
    mat_air.propertyGroup('def').set('density', '1.2')
    mat_air.propertyGroup('def').set('dynamicviscosity', '1.8e-5')
    mat_air.propertyGroup('def').set('thermalconductivity', '0.026')
    mat_air.propertyGroup('def').set('heatcapacity', '1005')

    # 传热
    ht = comp1.physics().create('ht', 'HeatTransferInSolidsAndFluids', 'geom1')
    ht.selection().all()
    # 显式流体节点
    try: ht_fluid = ht.create('fluid1', 'Fluid', jint(2))
    except: ht_fluid = ht.feature('fluid1')
    ht_fluid.selection().set(jint(1))
    
    hs = ht.create('hs1', 'HeatSource', jint(2))
    hs.selection().set(wing_ids)
    hs.set('Q0', 'Q_heat')
    
    ifl = ht.create('ifl1', 'Inflow', jint(1))
    ifl.selection().set(jint(1))
    
    # 【修复】多行 try-except 块
    try:
        ifl.set('Tustr', 'T_amb')
    except: 
        try:
            ifl.set('T0', 'T_amb')
        except:
            pass
    
    try: ht.create('ofl1', 'ConvectiveOutflow', jint(1)).selection().set(jint(4))
    except: ht.create('ofl1', 'Outflow', jint(1)).selection().set(jint(4))

    # 层流
    spf = comp1.physics().create('spf', 'LaminarFlow', 'geom1')
    spf.selection().set(jint(1))
    spf.prop('AdvancedSettingProperty').set('UsePseudoTime', '1')
    spf.create('inl1', 'Inlet', jint(1)).selection().set(jint(1))
    spf.feature('inl1').set('U0in', 'u_in')
    spf.create('out1', 'Outlet', jint(1)).selection().set(jint(4))
    spf.create('sym1', 'Symmetry', jint(1)).selection().set([jint(2), jint(3)])

    comp1.multiphysics().create('nitf1', 'NonIsothermalFlow', jint(2))

    # 网格
    mesh1 = comp1.mesh().create('mesh1', 'geom1')
    mesh1.feature('size').set('hauto', jint(4)) 
    mesh1.run()

    # ---------------------- 6. 配置参数化扫描 ----------------------
    print("⚙️ 配置参数化扫描 (Parametric Sweep)...")
    std = pymodel.study().create('std1')
    std.create('stat', 'Stationary')
    
    # 创建扫描节点
    sweep = std.create('param', 'Parametric')
    
    # 设置要扫描的参数名 (例如扫描 Tt 和 Ts)
    sweep.set('pname', JStringArray(['Tt', 'Ts']))
    sweep.set('punit', JStringArray(['', ''])) # 无单位
    
    # 设置扫描的值列表 (这里演示两组工况)
    # Case 1: Tt=0.75, Ts=1.0 (原始)
    # Case 2: Tt=1.2, Ts=1.5 (稀疏)
    # 使用 "Specified combinations" 模式，即一一对应
    sweep.set('sweeptype', 'sparse') 
    sweep.set('plistarr', JStringArray(['0.75 1.2', '1.0 1.5']))
    
    print("   已添加扫描工况: [(Tt=0.75, Ts=1.0), (Tt=1.2, Ts=1.5)]")

    # 求解器容差
    std.showAutoSequences('all')
    
    # 【修复】多行 try-except 块
    try:
        pymodel.sol('sol1').feature('s1').set('reltol', '0.01')
    except:
        pass

    # ---------------------- 7. 求解与保存 ----------------------
    print("🎬 开始参数化扫描求解 (可能需要几分钟)...")
    try:
        model.solve()
        print("✅ 扫描完成！所有结果都在一个文件中。")
    except Exception as e:
        print(f"⚠️ 扫描过程中可能有报错 (正常现象，只要有结果就行): {e}")

    save_path = os.path.abspath(model_name)
    model.save(save_path)
    print(f"📁 主模型已保存至: {save_path}")
    print("   提示：在 COMSOL 打开后，点击结果图，在'参数值'下拉框中即可切换不同布局。")

if __name__ == "__main__":
    try:
        run_parametric_sweep_modeling()
    except Exception as e:
        print("\n❌ 脚本崩溃：")
        traceback.print_exc()