import mph
import os
import jpype
import traceback
import logging
import csv  # 新增：用于读取外部数据文件

# ---------------------- 核心建模函数 (接收参数字典) ----------------------
def run_case(case_id, params):
    # 1. 初始化日志
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    
    # 根据 case_id 生成唯一的文件名
    model_name = f"naca_case_{case_id}.mph"
    
    print(f"\n🚀 [Case {case_id}] 启动 COMSOL 引擎...")
    print(f"   📋 布局参数: Tt={params['Tt']}, Ts={params['Ts']}, Tad={params['Tad']}")
    print(f"   📐 翼型参数: m={params['Ta']}, p={params['Twa']}, t={params['Tb']}")

    client = mph.start()
    model = client.create(f'NACA_Manual_ID_{case_id}')
    pymodel = model.java
    jint = jpype.java.lang.Integer
    JDoubleArray = jpype.JArray(jpype.JDouble)
    JStringArray = jpype.JArray(jpype.java.lang.String) 

    scale = 0.01 # 弦长基准 1cm

    # ---------------------- 2. 定义参数体系 ----------------------
    # 将传入的 params 写入 COMSOL 全局参数
    model.parameter('Ta',  str(params['Ta']))
    model.parameter('Twa', str(params['Twa']))
    model.parameter('Tb',  str(params['Tb']))
    model.parameter('Tt',  str(params['Tt']))
    model.parameter('Ts',  str(params['Ts']))
    model.parameter('Tad', str(params['Tad']))
    
    model.parameter('chord', f'{scale}[m]') 
    model.parameter('u_in', '1[m/s]')
    model.parameter('Q_heat', '5e7[W/m^3]')
    model.parameter('T_amb', '293.15[K]')

    # ---------------------- 3. 解析函数 (NACA 公式) ----------------------
    print("   🔧 录入 NACA 数学公式...")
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

    # ---------------------- 4. 几何构建 (动态计算坐标) ----------------------
    print("   📦 构建几何 (基于参数动态计算位置)...")
    comp1 = pymodel.component().create('comp1', True)
    geom1 = comp1.geom().create('geom1', 2)
    
    # 提取布局参数用于 Python 计算
    Tt_val = float(params['Tt'])
    Ts_val = float(params['Ts'])
    Tad_val = float(params['Tad'])
    
    y_factors = [-1, 0, 1] 
    
    # 计算风道尺寸
    cols = 8
    rows = 3
    x_total_width = (cols * (1 + Ts_val) + Tad_val) * scale + 0.15 
    y_total_height = (rows * Tt_val) * scale + 0.05
    
    rect_w = max(0.315, x_total_width)
    rect_h = max(0.1225, y_total_height)
    rect_x = -0.05
    rect_y = -rect_h / 2 + 0.01 
    
    for j in range(rows): 
        for i in range(cols): 
            tag = f'_{j}_{i}'
            geom1.feature().create("up"+tag, "ParametricCurve").set("parmax", "1").set("coord", ["xu(s)", "yu(s)"])
            geom1.feature().create("dn"+tag, "ParametricCurve").set("parmax", "1").set("coord", ["xl(s)", "yl(s)"])
            
            csol_name = "csol"+tag
            csol = geom1.feature().create(csol_name, "ConvertToSolid")
            csol.selection("input").set(JStringArray(["up"+tag, "dn"+tag]))
            csol.set("repairtol", 1e-5)
            
            # 动态计算平移坐标
            x_shift = (j % 2 != 0) * Tad_val * scale 
            x_pos = i * (1 + Ts_val) * scale + x_shift
            y_pos = y_factors[j] * Tt_val * scale 
            
            mov_feat = geom1.feature().create("mov"+tag, "Move")
            mov_feat.selection("input").set(JStringArray([csol_name]))
            mov_feat.set("displ", JDoubleArray([x_pos, y_pos]))

    # 创建背景矩形
    rect = geom1.feature().create('rect1', 'Rectangle')
    rect.set('size', JDoubleArray([rect_w, rect_h]))
    rect.set('pos', JDoubleArray([rect_x, rect_y]))
    
    print("   🔨 执行几何联合 (Form Union)...")
    geom1.run('fin')

    # ---------------------- 5. 材料分配 ----------------------
    print("   💎 分配材料...")
    # 铝 (24个翼型)
    mat_alum = comp1.material().create('mat_alum', 'Common')
    mat_alum.label('Aluminum')
    wing_ids = [jint(i) for i in range(2, 26)]
    mat_alum.selection().set(wing_ids) 
    mat_alum.propertyGroup('def').set('density', '2700')
    mat_alum.propertyGroup('def').set('thermalconductivity', '238')
    mat_alum.propertyGroup('def').set('heatcapacity', '900')

    # 空气 (背景)
    mat_air = comp1.material().create('mat_air', 'Common')
    mat_air.label('Air')
    mat_air.selection().set(jint(1)) 
    mat_air.propertyGroup('def').set('density', '1.2')
    mat_air.propertyGroup('def').set('dynamicviscosity', '1.8e-5')
    mat_air.propertyGroup('def').set('thermalconductivity', '0.026')
    mat_air.propertyGroup('def').set('heatcapacity', '1005')

    # ---------------------- 6. 物理场配置 ----------------------
    print("   🌡️ 配置物理场...")
    # 传热
    ht = comp1.physics().create('ht', 'HeatTransferInSolidsAndFluids', 'geom1')
    ht.selection().all()
    # 显式添加流体节点
    try:
        ht_fluid = ht.create('fluid1', 'Fluid', jint(2))
    except:
        ht_fluid = ht.feature('fluid1')
    ht_fluid.selection().set(jint(1))
    
    hs = ht.create('hs1', 'HeatSource', jint(2))
    hs.selection().set(wing_ids)
    hs.set('Q0', 'Q_heat')
    
    ifl = ht.create('ifl1', 'Inflow', jint(1))
    ifl.selection().set(jint(1))
    
    # 修复嵌套 try-except 语法错误，改写为标准格式
    try:
        ifl.set('Tustr', 'T_amb')
    except:
        try:
            ifl.set('T0', 'T_amb')
        except:
            pass
    
    try:
        ht.create('ofl1', 'ConvectiveOutflow', jint(1)).selection().set(jint(4))
    except:
        ht.create('ofl1', 'Outflow', jint(1)).selection().set(jint(4))

    # 层流
    spf = comp1.physics().create('spf', 'LaminarFlow', 'geom1')
    spf.selection().set(jint(1))
    spf.prop('AdvancedSettingProperty').set('UsePseudoTime', '1')
    spf.create('inl1', 'Inlet', jint(1)).selection().set(jint(1))
    spf.feature('inl1').set('U0in', 'u_in')
    spf.create('out1', 'Outlet', jint(1)).selection().set(jint(4))
    spf.create('sym1', 'Symmetry', jint(1)).selection().set([jint(2), jint(3)])

    comp1.multiphysics().create('nitf1', 'NonIsothermalFlow', jint(2))

    # ---------------------- 7. 求解与导出 ----------------------
    print("   ⏳ 生成网格并求解...")
    mesh1 = comp1.mesh().create('mesh1', 'geom1')
    mesh1.feature('size').set('hauto', jint(4)) 
    mesh1.run()
    
    std = pymodel.study().create('std1')
    std.create('stat', 'Stationary')
    std.showAutoSequences('all')
    
    # 设置容差
    try:
        pymodel.sol('sol1').feature('s1').set('reltol', '0.01')
    except:
        pass

    try:
        model.solve()
        print("   ✅ 求解成功！")
        
        # 导出图片
        res = pymodel.result
        try:
            res.remove('pg1')
        except:
            pass

        pg1 = res.create("pg1", "PlotGroup2D")
        pg1.set("data", "dset1")
        surf = pg1.feature().create("surf1", "Surface")
        surf.set("expr", "T")
        surf.set("rangecolormin", "293.15") 
        
        img_name = f"result_case_{case_id}_T.png"
        img_path = os.path.abspath(img_name)
        
        exp = res.export().create("img1", "Image")
        exp.set("sourceobject", "pg1")
        exp.set("filename", img_path)
        exp.set("size", "manual")
        exp.set("unit", "px")
        exp.set("height", "800")
        exp.set("width", "800")
        exp.run()
        print(f"   🖼️ 云图导出: {img_name}")
        
    except Exception as e:
        print(f"   ⚠️ 求解遇到问题: {e}")

    save_path = os.path.abspath(model_name)
    model.save(save_path)
    print(f"   📁 模型保存: {save_path}")
    
    # 清理内存
    client.remove(model)


# ---------------------- 数据加载辅助函数 ----------------------
def load_data_from_csv(file_path):
    """
    如果你的数据在 CSV 文件里，格式如下：
    Tt,Ts,Tad,Ta,Twa,Tb
    0.75,1.0,0.5,0.0,0.4,0.12
    ...
    """
    data = []
    if os.path.exists(file_path):
        with open(file_path, mode='r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 确保转换为 float
                cleaned_row = {k: float(v) for k, v in row.items()}
                data.append(cleaned_row)
    return data

# ---------------------- 主程序：批量循环 ----------------------
if __name__ == "__main__":
    
    # 【方式一】直接在这里粘贴你的数据列表
    MY_DATA = [
        # 第 1 组数据
        {'Tt': 0.75, 'Ts': 1.0, 'Tad': 0.5, 'Ta': 0.0, 'Twa': 0.4, 'Tb': 0.12},
        # 第 2 组数据
        {'Tt': 1.20, 'Ts': 1.5, 'Tad': 0.0, 'Ta': 0.02, 'Twa': 0.4, 'Tb': 0.12},
        # ... 可以在这里继续粘贴更多字典 ...
    ]

    # 【方式二】或者，如果有 CSV 文件，取消下面注释
    # MY_DATA = load_data_from_csv("my_parameters.csv")

    print(f"📋 计划运行 {len(MY_DATA)} 组仿真任务...\n")
    
    # 循环执行每一组数据
    for idx, params in enumerate(MY_DATA):
        try:
            run_case(idx, params)
        except Exception as e:
            print(f"\n❌ Case {idx} 运行中断：{e}")
            traceback.print_exc()
            continue # 遇到错误跳过，继续跑下一组

    print("\n🎉 所有任务执行完毕！")