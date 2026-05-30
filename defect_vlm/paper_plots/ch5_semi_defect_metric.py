"""
计算半监督训练相较于GT训练各个缺陷指标的提升情况
(优化为大画布缩放版，适合双图并排，严格绑定本地字体路径)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

def parse_metrics_txt(filepath):
    """解析 Ultralytics 导出的详细 metrics txt 文件"""
    metrics = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    for line in lines:
        parts = line.strip().split()
        # 过滤掉空行、表头、分割线以及 'all' 总体指标
        if len(parts) >= 5 and parts[0] not in ['Class', 'all', '-------------------------------------------------------------------']:
            class_name = parts[0]
            # 取最后两个浮点数为 mAP50 和 mAP50-95
            map50 = float(parts[-2])
            map95 = float(parts[-1])
            metrics[class_name] = {'map50': map50, 'map95': map95}
            
    return metrics

def plot_class_comparison(
    baseline_txt, ours_txt, output_dir, network_name, 
    times_font_path, zh_font_path
):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 验证字体路径是否存在
    if not os.path.exists(zh_font_path): raise FileNotFoundError(f"找不到中文字体: {zh_font_path}")
    if not os.path.exists(times_font_path): raise FileNotFoundError(f"找不到英文字体: {times_font_path}")

    # 1. 解析数据
    base_data = parse_metrics_txt(baseline_txt)
    ours_data = parse_metrics_txt(ours_txt)

    # 类别映射与排序 (保证 X 轴顺序一致)
    class_map = {
        'breakage': '破损', 'inclusion': '漆渣', 
        'scratch': '划痕', 'crater': '凹陷', 
        'run': '流挂', 'bulge': '凸起'
    }
    
    classes_en = list(class_map.keys())
    classes_zh = list(class_map.values())
    
    # 提取数值 (如果某个类找不到，默认填 0)
    base_m50 = [base_data.get(c, {}).get('map50', 0) for c in classes_en]
    base_m95 = [base_data.get(c, {}).get('map95', 0) for c in classes_en]
    ours_m50 = [ours_data.get(c, {}).get('map50', 0) for c in classes_en]
    ours_m95 = [ours_data.get(c, {}).get('map95', 0) for c in classes_en]

    # ==========================================
    # 2. 严格使用绝对路径定义各部分字号与字体
    # ==========================================
    BASE_FONT_SIZE = 21
    LEGEND_FONT_SIZE = 15
    ANNOTATE_SIZE = 13  # 柱子上方的数据标签字号

    font_zh = fm.FontProperties(fname=zh_font_path, size=BASE_FONT_SIZE)
    font_en = fm.FontProperties(fname=times_font_path, size=BASE_FONT_SIZE)
    font_ticks = fm.FontProperties(fname=times_font_path, size=BASE_FONT_SIZE - 2)
    font_legend = fm.FontProperties(fname=zh_font_path, size=LEGEND_FONT_SIZE)
    font_anno = fm.FontProperties(fname=times_font_path, size=ANNOTATE_SIZE)

    # 仅保留这一个全局设置，去除负号显示bug
    plt.rcParams['axes.unicode_minus'] = False

    # 配色：Baseline 蓝色，Ours 红色
    COLOR_BASE = '#4DBBD5'  
    COLOR_OURS = '#E64B35'  

    x = np.arange(len(classes_zh))
    width = 0.35

    # ==========================================
    # 3. 内部绘图函数 (绘制单张独立图像)
    # ==========================================
    def draw_and_save_bar_chart(data_base, data_ours, ylabel, save_filename):
        # 设定为 (9, 6)，宽度充足，缩放后字体依然清晰
        fig, ax = plt.subplots(figsize=(9, 6), dpi=300)

        # 绘制柱状图，加上白色边框提升质感
        rects1 = ax.bar(x - width/2, data_base, width, 
                        label='Baseline', 
                        color=COLOR_BASE, alpha=0.9, edgecolor='white', linewidth=1.0)
        rects2 = ax.bar(x + width/2, data_ours, width, 
                        label='Ours (静态半监督)', 
                        color=COLOR_OURS, alpha=0.9, edgecolor='white', linewidth=1.0)

        # 在柱子上方标注精确数值 (加入 rotation=90 防止大字号重叠)
        def autolabel(rects):
            for rect in rects:
                height = rect.get_height()
                if height > 0:
                    ax.annotate(f'{height:.3f}',
                                xy=(rect.get_x() + rect.get_width() / 2, height),
                                xytext=(0, 3),  # 垂直偏移3个点
                                textcoords="offset points",
                                ha='center', va='bottom', rotation=90, 
                                fontproperties=font_anno, color='#333333')

        autolabel(rects1)
        autolabel(rects2)

        # ==========================================
        # 4. 字体强制绑定与边框美化 (顶刊规范)
        # ==========================================
        # X 轴：中文类别
        ax.set_xticks(x)
        ax.set_xticklabels(classes_zh, fontproperties=font_zh)
        
        # Y 轴：英文字母标签
        ax.set_ylabel(ylabel, fontproperties=font_en)
        
        # 强制遍历Y轴刻度数字，绑定为 Times New Roman
        for label in ax.get_yticklabels():
            label.set_fontproperties(font_ticks)
            
        # 隐藏右侧与顶部边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # 加粗左侧和底部边框与刻度
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.tick_params(width=1.5, length=6)
        
        # 添加淡网格线辅助对齐
        ax.grid(axis='y', linestyle='--', alpha=0.3)
        
        # 扩大 Y 轴上限，留出空间放垂直的数据标签和图例
        max_val = max(max(data_base), max(data_ours))
        ax.set_ylim(0, max_val * 1.25)

        # 添加图例：置于正上方中心
        ax.legend(frameon=True, prop=font_legend, loc='upper center', 
                  bbox_to_anchor=(0.5, 1.12), ncol=2, framealpha=0.9, edgecolor='gray')

        plt.tight_layout()
        
        # 保存为高质量 PDF 矢量图
        save_path = os.path.join(output_dir, save_filename)
        plt.savefig(save_path, bbox_inches='tight', dpi=600)
        plt.close()
        print(f"✅ 已成功保存高质量对比图像: {save_path}")

    # ==========================================
    # 5. 生成两张独立图片 (后缀已改为 .pdf)
    # ==========================================
    draw_and_save_bar_chart(
        base_m50, ours_m50, 
        ylabel='mAP@50', 
        save_filename=f'{network_name}_class_improvement_map50.pdf'
    )
    
    draw_and_save_bar_chart(
        base_m95, ours_m95, 
        ylabel='mAP@50:95', 
        save_filename=f'{network_name}_class_improvement_map50_95.pdf'
    )


if __name__ == "__main__":
    OUTPUT_DIR = '/data/ZS/defect-vlm/output/figures/静态伪标签分析'
    TIMES_FONT_PATH = '/data/ZS/defect-vlm/defect_vlm/paper_plots/fonts/times.ttf'
    ZH_FONT_PATH = '/data/ZS/defect-vlm/defect_vlm/paper_plots/fonts/simsun.ttc' 

    TXT_H_BASELINE = '/data/ZS/defect-vlm/output/yolo_decect/gt_row3/detailed_metrics.txt'
    TXT_H_OURS = '/data/ZS/defect-vlm/output/yolo_decect/iter0_row3/detailed_metrics.txt'
    
    TXT_V_BASELINE = '/data/ZS/defect-vlm/output/yolo_decect/gt_col3/detailed_metrics.txt'
    TXT_V_OURS = '/data/ZS/defect-vlm/output/yolo_decect/iter0_col3/detailed_metrics.txt'

    # 1. 绘制横向光 (YOLO_h) 的两张独立图像
    plot_class_comparison(
        baseline_txt=TXT_H_BASELINE, 
        ours_txt=TXT_H_OURS, 
        output_dir=OUTPUT_DIR, 
        network_name='YOLO_h', 
        times_font_path=TIMES_FONT_PATH, 
        zh_font_path=ZH_FONT_PATH
    )