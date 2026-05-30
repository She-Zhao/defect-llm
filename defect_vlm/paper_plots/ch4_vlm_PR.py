"""
计算消融实验中不同微调策略下，各类缺陷 Precision 和 Recall 的对比图
(优化为大画布缩放版，适合双图并排，严格绑定本地字体路径)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

def parse_vlm_metrics_txt(filepath):
    """解析 VLM 导出的详细分类报告 txt 文件"""
    metrics = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    start_parsing = False
    for line in lines:
        if "详细分类报告" in line:
            start_parsing = True
            continue
        
        if start_parsing:
            parts = line.strip().split()
            # 去掉了 'background'
            if len(parts) >= 5 and parts[0] in ['breakage', 'inclusion', 'crater', 'bulge', 'scratch', 'run']:
                class_name = parts[0]
                precision = float(parts[1])
                recall = float(parts[2])
                metrics[class_name] = {'P': precision, 'R': recall}
                
    return metrics

def plot_multi_method_comparison(
    methods_dict, output_dir, 
    times_font_path, zh_font_path
):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 验证字体路径是否存在
    if not os.path.exists(zh_font_path): raise FileNotFoundError(f"找不到中文字体: {zh_font_path}")
    if not os.path.exists(times_font_path): raise FileNotFoundError(f"找不到英文字体: {times_font_path}")

    # ==========================================
    # 1. 严格使用绝对路径定义各部分字号与字体
    # ==========================================
    BASE_FONT_SIZE = 21
    LEGEND_FONT_SIZE = 15
    ANNOTATE_SIZE = 13  # 柱子上的具体数值，略小一点防止重叠
    
    font_zh = fm.FontProperties(fname=zh_font_path, size=BASE_FONT_SIZE)
    font_en = fm.FontProperties(fname=times_font_path, size=BASE_FONT_SIZE)
    font_ticks = fm.FontProperties(fname=times_font_path, size=BASE_FONT_SIZE - 2)
    font_legend = fm.FontProperties(fname=zh_font_path, size=LEGEND_FONT_SIZE)
    font_anno = fm.FontProperties(fname=times_font_path, size=ANNOTATE_SIZE)

    # 仅保留这一个全局设置，去除负号显示bug
    plt.rcParams['axes.unicode_minus'] = False

    class_map = {
        'breakage': '破损', 
        'inclusion': '漆渣', 
        'crater': '凹陷', 
        'bulge': '凸起',
        'scratch': '划痕', 
        'run': '流挂'
    }
    
    classes_en = list(class_map.keys())
    classes_zh = list(class_map.values())
    
    parsed_data = {}
    for method_name, filepath in methods_dict.items():
        parsed_data[method_name] = parse_vlm_metrics_txt(filepath)

    # 学术经典配色
    COLORS = ['#4DBBD5', '#00A087', '#3C5488', '#F39B7F', '#E64B35']
    
    x = np.arange(len(classes_zh))
    num_methods = len(methods_dict)
    total_width = 0.82 
    width = total_width / num_methods 

    def draw_and_save_bar_chart(metric_key, ylabel, save_filename):
        # ==========================================
        # 2. 大画布设定与画图逻辑
        # ==========================================
        # 设定为 (9, 6)，宽度充足，缩放后字体依然清晰
        fig, ax = plt.subplots(figsize=(9, 6), dpi=300)

        rects_list = []
        method_names = list(methods_dict.keys())
        offsets = [ (i - num_methods/2 + 0.5) * width for i in range(num_methods) ]

        for i, method_name in enumerate(method_names):
            data_values = [parsed_data[method_name].get(c, {}).get(metric_key, 0) for c in classes_en]
            
            rects = ax.bar(x + offsets[i], data_values, width, 
                           label=method_name, 
                           color=COLORS[i], alpha=0.9, edgecolor='white', linewidth=1.0)
            rects_list.append(rects)

        # 标注柱子上的具体数值
        def autolabel(rects):
            for rect in rects:
                height = rect.get_height()
                if height > 0:
                    ax.annotate(f'{height:.3f}',
                                xy=(rect.get_x() + rect.get_width() / 2, height),
                                xytext=(0, 3),  
                                textcoords="offset points",
                                ha='center', va='bottom', rotation=90, 
                                fontproperties=font_anno, color='#333333')

        for rects in rects_list:
            autolabel(rects)

        # ==========================================
        # 3. 字体强制绑定与边框美化 (顶刊规范)
        # ==========================================
        # X轴汉字类别
        ax.set_xticks(x)
        ax.set_xticklabels(classes_zh, fontproperties=font_zh)
        
        # Y轴英文标题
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
        
        # Y轴留出极大空间(1.20)给 90 度旋转的数据标签和顶部的图例
        ax.set_ylim(0, 1.25) 

        # 图例折成 3 列（ncol=3），挂在图表正上方
        ax.legend(frameon=True, prop=font_legend, loc='upper center', 
                  bbox_to_anchor=(0.5, 1.05), ncol=3, framealpha=0.9, edgecolor='gray')

        plt.tight_layout()
        
        # 统一保存为高质量 PDF 矢量图 (学术最佳实践)
        save_path = os.path.join(output_dir, save_filename)
        plt.savefig(save_path, bbox_inches='tight', dpi=600)
        plt.close()
        print(f"✅ 已成功保存紧凑版图像: {save_path}")

    # 将后缀由 png 改为了 pdf
    draw_and_save_bar_chart(metric_key='P', ylabel='Precision', save_filename='Ablation_Precision_Comparison.pdf')
    draw_and_save_bar_chart(metric_key='R', ylabel='Recall', save_filename='Ablation_Recall_Comparison.pdf')


if __name__ == "__main__":
    # ================= 路径配置 =================
    BASE_DIR = '/data/ZS/defect-vlm/output/figures/蒸馏模型效果_val_merged_general_recall1'
    OUTPUT_DIR = '/data/ZS/defect-vlm/output/figures/ch4_VLM消融实验对比图'
    
    TIMES_FONT_PATH = '/data/ZS/defect-vlm/defect_vlm/paper_plots/fonts/times.ttf'
    ZH_FONT_PATH = '/data/ZS/defect-vlm/defect_vlm/paper_plots/fonts/simsun.ttc' 
    
    METHODS_DICT = {
        'Baseline (仅名称)': os.path.join(BASE_DIR, 'v1_LM.txt'),
        '+ 图像描述': os.path.join(BASE_DIR, 'v4_LM_defect_only.txt'),
        '+ 思维链推理': os.path.join(BASE_DIR, 'v5_LM_cot_defect.txt'),
        '端到端混合微调': os.path.join(BASE_DIR, 'v6_LM_step12_defect.txt'),
        'Ours (课程学习)': os.path.join(BASE_DIR, 'v11_stage3_LM_PRO_VIT_26k.txt')
    }
    # ============================================

    plot_multi_method_comparison(
        methods_dict=METHODS_DICT, 
        output_dir=OUTPUT_DIR, 
        times_font_path=TIMES_FONT_PATH, 
        zh_font_path=ZH_FONT_PATH
    )