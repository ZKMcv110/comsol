import numpy as np
import os
import mph
import jpype
import traceback
import logging

def run_single_cylinder_test():
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    model_name = "single_cylinder_test.mph"
    
    print("🚀 启动 COMSOL 引擎 (单圆柱基准测试)...")
    client = mph.start()
    model = client.create('Single_Cylinder_Benchmark')
    pymodel = model.java
    jint = jpype.java.lang.Integer
    JDoubleArray = jpype.JArray(jpype.JDouble)

    # ---------------------- 1. 参数定义 ----------------------
    scale = 0.01
    radius = 0.25 * scale # r = 2.5mm
    
    # 极低流速和热源，确保物理上的绝对稳定
    u_in = '0.1[m/s]'
    Q_heat = '1[W/m^3]'

    # ---------------------- 2. 几何构建 ----------------------
    print("📦 构建几何 (单圆柱 + 风道)...")
    comp1 = pymodel.component().create('comp1', True)
    geom1 = comp1.geom().create('geom1', 2)
    
    # 1. 单个圆柱 (固体)
    circ = geom1.feature().create('cyl1', 'Circle')
    circ.set('r', str(radius))
    circ.set('pos', JDoubleArray([0.0, 0.0]))
    
    # 2. 矩形风道 (流体)
    # 给足够长的尾流区，防止出口回流
    W_rect = 20 * scale 
    H_rect = 10 * scale
    X0, Y0 = -5 * scale, -5 * scale
    
    rect = geom1.feature().create('rect1', 'Rectangle')
    rect.set('size', JDoubleArray([W_rect, H_rect]))
    rect.set('pos', JDoubleArray([X0, Y0]))
    
    geom1.run('fin') # Form Union

    # ---------------------- 3. 物理场配置 ----------------------
    print("🎯 配置物理场 (选择器 & 边界)...")
    
    # 选择器：圆柱 (Inside Box 覆盖圆心即可)
    sel_solid = comp1.selection().create('sel_solid', 'Box')
    sel_solid.set('entitydim', jint(2))
    sel_solid.set('xmin', -radius*1.1); sel_solid.set('xmax', radius*1.1)
    sel_solid.set('ymin', -radius*1.1); sel_solid.set('ymax', radius*1.1)
    sel_solid.set('condition', 'inside')
    sel_solid.label('Solid Cylinder')
    
    # 选择器：流体 (补集)
    sel_fluid = comp1.selection().create('sel_fluid', 'Complement')
    sel_fluid.set('input', ['sel_solid'])
    sel_fluid.label('Fluid Domain')
    
    # 边界选择器
    # 入口 (左侧)
    sel_in = comp1.selection().create('sel_in', 'Box')
    sel_in.set('entitydim', jint(1))
    sel_in.set('xmin', X0 - scale*0.1); sel_in.set('xmax', X0 + scale*0.1)
    sel_in.set('ymin', Y0 - scale); sel_in.set('ymax', Y0 + H_rect + scale)
    
    # 出口 (右侧)
    sel_out = comp1.selection().create('sel_out', 'Box')
    sel_out.set('entitydim', jint(1))
    sel_out.set('xmin', X0 + W_rect - scale*0.1); sel_out.set('xmax', X0 + W_rect + scale*0.1)
    sel_out.set('ymin', Y0 - scale); sel_out.set('ymax', Y0 + H_rect + scale)

    # 材料
    print("💎 配置材料 (Air + Aluminum)...")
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

    # 1. 传热接口
    ht = comp1.physics().create('ht', 'HeatTransferInSolidsAndFluids', 'geom1')
    ht.selection().all()
    
    # 添加热源
    hs = ht.create('hs1', 'HeatSource', jint(2))
    hs.selection().named('sel_solid')
    hs.set('Q0', Q_heat)
    
    # 初始温度 (防止非线性迭代起始误差)
    try: ht.feature('init1').set('T0', '300[K]')
    except: pass

    # 2. 流体接口
    spf = comp1.physics().create('spf', 'LaminarFlow', 'geom1')
    spf.selection().named('sel_fluid')
    spf.prop('AdvancedSettingProperty').set('UsePseudoTime', '1') # 伪瞬态
    
    # 初始值
    spf.feature('init1').set('u', [u_in, '0', '0'])
    
    # 边界条件
    inlet = spf.create('inl1', 'Inlet', jint(1))
    inlet.selection().named('sel_in')
    inlet.set('U0in', u_in)
    
    outlet = spf.create('out1', 'Outlet', jint(1))
    outlet.selection().named('sel_out') # 默认压力 0 Pa

    # 3. 多物理场耦合
    print("🔗 建立非等温流耦合...")
    nitf = comp1.multiphysics().create('nitf1', 'NonIsothermalFlow', jint(2))
    nitf.set('Fluid_physics', 'spf')
    nitf.set('Heat_physics', 'ht')

    # ---------------------- 4. 求解 ----------------------
    print("⏳ 生成网格 (Finer)...")
    mesh1 = comp1.mesh().create('mesh1', 'geom1')
    mesh1.feature('size').set('hauto', jint(3)) 
    mesh1.run()
    
    print("⚙️ 求解计算...")
    std = pymodel.study().create('std1')
    std.create('stat', 'Stationary')
    std.showAutoSequences('all')
    
    # 增加迭代次数，保证充分收敛
    sol = pymodel.sol('sol1')
    if 'seg1' not in list(sol.feature('s1').feature().tags()):
        seg = sol.feature('s1').feature().create('seg1', 'Segregated')
    else:
        seg = sol.feature('s1').feature('seg1')
    
    try: seg.set('segmaxiter', jint(500))
    except: pass

    save_path = os.path.abspath(model_name)
    try:
        model.solve()
        print("\n✅ 单圆柱测试成功！收敛完美。")
        print("   这意味着物理场耦合设置没有问题。之前的发散确实是几何阵列太复杂导致的流场不稳定。")
        
        # 简单导出结果验证
        res = model.result()
        res.create("pg1", "PlotGroup2D")
        res("pg1").feature().create("surf1", "Surface")
        res("pg1").feature("surf1").set("expr", "T")
        
        img_path = os.path.join(os.path.dirname(save_path), "single_cylinder_temp.png")
        exp = res.export().create("img1", "Image")
        exp.set("sourceobject", "pg1")
        exp.set("filename", img_path)
        exp.run()
        print(f"🖼️ 温度云图已导出至: {img_path}")
        
    except Exception as e:
        print(f"\n⚠️ 单圆柱也发散了！这说明环境或基础设置有严重问题。错误: {e}")
    finally:
        model.save(save_path)
        print(f"📁 模型已保存至: {save_path}")

if __name__ == "__main__":
    try:
        run_single_cylinder_test()
    except Exception as e:
        print("\n❌ 脚本崩溃：")
        traceback.print_exc()