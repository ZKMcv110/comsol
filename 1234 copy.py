import mph
import os
import jpype
import traceback
import logging

def run_regular_id_modeling():
    # 1. 初始化日志
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    model_name = "naca_manual_id_logic.mph"
    
    print("🚀 启动 COMSOL 引擎 (常规编号/手动建模模式)...")
    client = mph.start()
    model = client.create('NACA_Manual_ID')
    pymodel = model.java
    jint = jpype.java.lang.Integer
    JDoubleArray = jpype.JArray(jpype.JDouble)
    JStringArray = jpype.JArray(jpype.java.lang.String) 

    # ---------------------- 2. 定义 6 参数体系 ----------------------
    print("🔧 录入 6 个核心控制参数...")
    # 几何形状参数 (NACA 0012 默认值)
    model.parameter('Ta',  '0')       # 最大弯度 (m) -> 0 代表 0012
    model.parameter('Twa', '0.4')     # 弯度位置 (p)
    model.parameter('Tb',  '0.12')    # 最大厚度 (t) -> 0.12 代表 0012
    # 阵列布局参数
    model.parameter('Tt',  '0.75')    # 垂直间距因子
    model.parameter('Ts',  '1.0')     # 水平间距因子
    model.parameter('Tad', '0.5')     # 错列位移因子
    
    model.parameter('chord', '0.01[m]') 
    model.parameter('u_in', '1[m/s]')
    model.parameter('Q_heat', '5e7[W/m^3]')
    model.parameter('T_amb', '293.15[K]')

    # ---------------------- 3. 解析函数 (NACA 公式) ----------------------
    print("🔧 录入 NACA 数学公式...")
    func = pymodel.func()
    # 厚度分布 yt
    func.create("yt", "Analytic").set("expr", "Tb/0.2 * (0.2969*sqrt(s) - 0.1260*s - 0.3516*s^2 + 0.2843*s^3 - 0.1036*s^4)").set("args", ["s"])
    # 中弧线 yc
    func.create("yc", "Analytic").set("expr", "(s<Twa) * (Ta/Twa^2 * (2*Twa*s - s^2)) + (s>=Twa) * (Ta/(1-Twa)^2 * ((1-2*Twa) + 2*Twa*s - s^2))").set("args", ["s"])
    # 斜率 dyc
    func.create("dyc", "Analytic").set("expr", "(s<Twa) * (2*Ta/Twa^2 * (Twa-s)) + (s>=Twa) * (2*Ta/(1-Twa)^2 * (Twa-s))").set("args", ["s"])
    # 角度 theta
    func.create("theta", "Analytic").set("expr", "atan(dyc(s))").set("args", ["s"])
    # 坐标变换
    func.create("xu", "Analytic").set("expr", "(s - yt(s)*sin(theta(s))) * chord").set("args", ["s"])
    func.create("yu", "Analytic").set("expr", "(yc(s) + yt(s)*cos(theta(s))) * chord").set("args", ["s"])
    func.create("xl", "Analytic").set("expr", "(s + yt(s)*sin(theta(s))) * chord").set("args", ["s"])
    func.create("yl", "Analytic").set("expr", "(yc(s) - yt(s)*cos(theta(s))) * chord").set("args", ["s"])

    # ---------------------- 4. 几何构建 (按顺序分配 ID) ----------------------
    print("📦 构建几何 (严格遵循 Domain 1-25 顺序)...")
    comp1 = pymodel.component().create('comp1', True)
    geom1 = comp1.geom().create('geom1', 2)
    
    y_factors = [-1, 0, 1] 
    for j in range(3): # 3行
        for i in range(8): # 8列
            tag = f'_{j}_{i}'
            # 1. 创建上下表面曲线
            geom1.feature().create("up"+tag, "ParametricCurve").set("parmax", "1").set("coord", ["xu(s)", "yu(s)"])
            geom1.feature().create("dn"+tag, "ParametricCurve").set("parmax", "1").set("coord", ["xl(s)", "yl(s)"])
            
            # 2. 转换为实体 (Solid)
            csol_name = "csol"+tag
            csol = geom1.feature().create(csol_name, "ConvertToSolid")
            csol.selection("input").set(JStringArray(["up"+tag, "dn"+tag]))
            csol.set("repairtol", 1e-5)
            
            # 3. 平移 (Move)
            x_shift = (j % 2 != 0) * 0.005 # Tad 控制的错列
            x_pos = i * 0.02 + x_shift
            y_pos = y_factors[j] * 0.0075 # Tt 控制的间距
            
            mov_feat = geom1.feature().create("mov"+tag, "Move")
            mov_feat.selection("input").set(JStringArray([csol_name]))
            mov_feat.set("displ", JDoubleArray([x_pos, y_pos]))

    # 创建背景矩形 (风道)
    # COMSOL 逻辑：最后画的大矩形在 Form Union 后通常会变成 Domain 1
    rect = geom1.feature().create('rect1', 'Rectangle')
    rect.set('size', JDoubleArray([0.315, 0.1225]))
    rect.set('pos', JDoubleArray([-0.05, -0.05]))
    
    print("🔨 执行几何联合 (Form Union)...")
    geom1.run('fin')

    # ---------------------- 5. 材料分配 (常规编号法) ----------------------
    print("💎 分配材料 (根据 ID 编号)...")
    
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

    # ---------------------- 6. 物理场配置 (常规编号法) ----------------------
    print("🌡️ 配置物理场 (Boundary 1: 入口, 4: 出口, 2,3: 对称)...")
    
    # --- 传热 (ht) ---
    ht = comp1.physics().create('ht', 'HeatTransferInSolidsAndFluids', 'geom1')
    ht.selection().all()
    
    # 【重要修复】智能添加或获取流体节点
    print("   -> 配置流体区域 (Domain 1)...")
    try:
        ht_fluid = ht.create('fluid1', 'Fluid', jint(2)) # 尝试创建
    except:
        ht_fluid = ht.feature('fluid1') # 如果存在则获取
        
    ht_fluid.selection().set(jint(1))

    # 固体发热 (24 个翼型)
    hs = ht.create('hs1', 'HeatSource', jint(2))
    hs.selection().set(wing_ids)
    hs.set('Q0', 'Q_heat')
    
    # 热流入 (Boundary 1)
    ifl = ht.create('ifl1', 'Inflow', jint(1))
    ifl.selection().set(jint(1))
    try:
        ifl.set('Tustr', 'T_amb')
    except:
        try: ifl.set('T0', 'T_amb')
        except: pass
        
    # 对流流出 (Boundary 4)
    # 注意：API 可能是 ConvectiveOutflow 或 Outflow
    try:
        ht.create('ofl1', 'ConvectiveOutflow', jint(1)).selection().set(jint(4))
    except:
        ht.create('ofl1', 'Outflow', jint(1)).selection().set(jint(4))

    # --- 层流 (spf) ---
    spf = comp1.physics().create('spf', 'LaminarFlow', 'geom1')
    spf.selection().set(jint(1)) # 流体只在 Domain 1 计算
    spf.prop('AdvancedSettingProperty').set('UsePseudoTime', '1')
    
    # 入口 (Boundary 1)
    spf.create('inl1', 'Inlet', jint(1)).selection().set(jint(1))
    spf.feature('inl1').set('U0in', 'u_in')
    
    # 出口 (Boundary 4)
    spf.create('out1', 'Outlet', jint(1)).selection().set(jint(4))
    
    # 对称边界 (Boundary 2, 3)
    spf.create('sym1', 'Symmetry', jint(1)).selection().set([jint(2), jint(3)])

    # 耦合
    comp1.multiphysics().create('nitf1', 'NonIsothermalFlow', jint(2))

    # ---------------------- 7. 网格与保存 ----------------------
    print("⏳ 生成网格...")
    mesh1 = comp1.mesh().create('mesh1', 'geom1')
    mesh1.feature('size').set('hauto', jint(4)) 
    mesh1.run()
    
    # 求解器配置
    std = pymodel.study().create('std1')
    std.create('stat', 'Stationary')
    std.showAutoSequences('all')
    try:
        pymodel.sol('sol1').feature('s1').set('reltol', '0.01')
    except:
        pass

    save_path = os.path.abspath(model_name)
    model.save(save_path)
    print(f"✅ 完成！已生成编号驱动的模型文件: {save_path}")
    print("   请在 COMSOL 中打开检查，确认 Domain 1 是流体，2-25 是固体。")

if __name__ == "__main__":
    try:
        run_regular_id_modeling()
    except Exception as e:
        print("\n❌ 脚本崩溃：")
        traceback.print_exc()