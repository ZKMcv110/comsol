import numpy as np
import os
import mph
import jpype
import traceback
import logging

# ---------------------- 1. 布局参数 (保留您的阵列逻辑) ----------------------
class LayoutParameters:
    def __init__(self, Tt=0.75, Ts=1.0, Tad=0.5):
        self.Tt = Tt    # 垂直间距因子
        self.Ts = Ts    # 水平间距因子
        self.Tad = Tad  # 错列位移因子

def run_circle_array_simulation():
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    model_name = "circle_array_converged.mph"
    
    # 布局参数 (保持不变)
    layout = LayoutParameters(Tt=0.75, Ts=1.0, Tad=0.5)
    
    # 物理尺度
    scale = 0.01  # 基准尺寸 1cm
    radius = 0.25 * scale # 圆半径设为 2.5mm (直径 5mm)
    
    print("🚀 启动 COMSOL 引擎 (圆柱基准 - 延长流道 + 增加迭代)...")
    client = mph.start()
    model = client.create('Circle_Benchmark')
    pymodel = model.java
    jint = jpype.java.lang.Integer
    JDoubleArray = jpype.JArray(jpype.JDouble)

    # ---------------------- 1. 全局参数 ----------------------
    # 低流速稳态
    model.parameter('u_in', '0.1[m/s]')
    # 【修复 1】极低热源，先保证流场能算通 (Cold Flow Check)
    model.parameter('Q_heat', '1[W/m^3]') 

    # ---------------------- 2. 几何构建 (24 个圆) ----------------------
    print("📦 构建几何 (3x8 圆柱阵列)...")
    comp1 = pymodel.component().create('comp1', True)
    geom1 = comp1.geom().create('geom1', 2)
    
    num_rows, num_cols = 3, 8
    
    # 计算阵列范围用于生成风道
    x_max_arr = (num_cols * (layout.Ts + 1.0) + layout.Tad) * scale
    y_max_arr = (num_rows * layout.Tt) * scale
    
    # 【优化 1】大幅延长出口区域 (W_rect)
    # 之前的 15*scale 可能导致尾流截断，引发 "Linear solver error"
    # 改为 40*scale，给尾流充分的发展空间
    W_rect = x_max_arr + 40 * scale 
    H_rect = y_max_arr + 10 * scale
    X0, Y0 = -5 * scale, -5 * scale

    for j in range(num_rows):
        for i in range(num_cols):
            tag = f'cyl_{j}_{i}'
            stagger = (j % 2 != 0) * layout.Tad * scale
            x_pos = i * (layout.Ts + 1.0) * scale + stagger
            y_pos = (j - (num_rows-1)/2) * layout.Tt * scale
            
            circ = geom1.feature().create(tag, 'Circle')
            circ.set('r', str(radius))
            circ.set('pos', JDoubleArray([x_pos, y_pos]))

    # 背景风道
    rect = geom1.feature().create('rect1', 'Rectangle')
    rect.set('size', JDoubleArray([W_rect, H_rect]))
    rect.set('pos', JDoubleArray([X0, Y0]))
    
    geom1.run('fin') # Form Union

    # ---------------------- 3. 物理场配置 ----------------------
    print("🎯 配置物理场 (修复选择逻辑)...")
    
    # 【修复 2】强制选择模式为 "inside" (完全包含)
    sel_solid = comp1.selection().create('sel_solid', 'Box')
    sel_solid.set('entitydim', jint(2))
    sel_solid.set('xmin', -scale)
    sel_solid.set('xmax', x_max_arr + scale)
    sel_solid.set('ymin', Y0 + scale)
    sel_solid.set('ymax', Y0 + H_rect - scale)
    sel_solid.set('condition', 'inside') 
    sel_solid.label('Solid Cylinders')
    
    sel_fluid = comp1.selection().create('sel_fluid', 'Complement')
    sel_fluid.set('input', ['sel_solid'])
    sel_fluid.label('Fluid Domain')
    
    # 【修复 3】明确设置 Inlet/Outlet 的 Y 轴范围
    sel_in = comp1.selection().create('sel_in', 'Box')
    sel_in.set('entitydim', jint(1))
    sel_in.set('xmin', X0 - scale*0.1); sel_in.set('xmax', X0 + scale*0.1)
    sel_in.set('ymin', Y0 - scale); sel_in.set('ymax', Y0 + H_rect + scale) 
    sel_in.label('Inlet Boundary')
    
    sel_out = comp1.selection().create('sel_out', 'Box')
    sel_out.set('entitydim', jint(1))
    sel_out.set('xmin', X0 + W_rect - scale*0.1); sel_out.set('xmax', X0 + W_rect + scale*0.1)
    sel_out.set('ymin', Y0 - scale); sel_out.set('ymax', Y0 + H_rect + scale) 
    sel_out.label('Outlet Boundary')

    # 材料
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

    # 传热接口
    ht = comp1.physics().create('ht', 'HeatTransferInSolidsAndFluids', 'geom1')
    ht.selection().all()
    hs = ht.create('hs1', 'HeatSource', jint(2))
    hs.selection().named('sel_solid')
    hs.set('Q0', 'Q_heat')

    # 流体接口 (层流)
    spf = comp1.physics().create('spf', 'LaminarFlow', 'geom1')
    spf.selection().named('sel_fluid')
    spf.prop('AdvancedSettingProperty').set('UsePseudoTime', '1') # 伪瞬态
    spf.feature('init1').set('u', ['u_in', '0', '0'])
    
    try: ht.feature('init1').set('T0', '300[K]')
    except: pass

    inlet = spf.create('inl1', 'Inlet', jint(1))
    inlet.selection().named('sel_in')
    inlet.set('U0in', 'u_in')
    
    outlet = spf.create('out1', 'Outlet', jint(1))
    outlet.selection().named('sel_out')

    # 耦合
    comp1.multiphysics().create('nitf1', 'NonIsothermalFlow', jint(2))

    # ---------------------- 4. 求解 ----------------------
    print("⏳ 生成网格 (Finer)...")
    mesh1 = comp1.mesh().create('mesh1', 'geom1')
    mesh1.feature('size').set('hauto', jint(3)) 
    mesh1.run()
    
    print("⚙️ 求解计算 (高迭代次数)...")
    std = pymodel.study().create('std1')
    std.create('stat', 'Stationary')
    std.showAutoSequences('all')
    
    # 获取默认生成的分离式求解器
    sol = pymodel.sol('sol1')
    if 'seg1' not in list(sol.feature('s1').feature().tags()):
        seg = sol.feature('s1').feature().create('seg1', 'Segregated')
    else:
        seg = sol.feature('s1').feature('seg1')
    
    # 【优化 2】增加最大迭代次数 (从默认 100 增至 500)
    # 残差已经降到 0.41，说明方向是对的，只是需要更多时间
    try:
        seg.set('segmaxiter', jint(500)) 
        print("   已增加最大迭代次数至 500")
    except:
        # 兼容不同版本属性名
        try: seg.set('niter', jint(500))
        except: pass

    save_path = os.path.abspath(model_name)
    try:
        model.solve()
        print("✅ 圆柱阵列求解成功！")
        print("   如果这次成功了，下一步就是把 Circle 换回 NACA。")
    except Exception as e:
        print(f"⚠️ 依然发散。错误: {e}")
    finally:
        model.save(save_path)
        print(f"📁 结果已保存至: {save_path}")

if __name__ == "__main__":
    try:
        run_circle_array_simulation()
    except Exception as e:
        print("\n❌ 脚本崩溃：")
        traceback.print_exc()