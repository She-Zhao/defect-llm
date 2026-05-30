"""
统计人工标注数据集的各项指标
"""
import json
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

def load_and_process_data(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    img_info = {img['id']: (img['width'], img['height']) for img in data['images']}
    all_img_ids = list(img_info.keys())
    random.seed(42) 
    random.shuffle(all_img_ids)
    split_idx = int(len(all_img_ids) * 0.8)
    train_ids = set(all_img_ids[:split_idx])
    val_ids = set(all_img_ids[split_idx:])
    
    train_stats = {'xc': [], 'yc': [], 'w': [], 'h': []}
    val_stats = {'xc': [], 'yc': [], 'w': [], 'h': []}
    
    for ann in data['annotations']:
        img_id = ann['image_id']
        if img_id not in img_info: continue
            
        img_w, img_h = img_info[img_id]
        x_min, y_min, bbox_w, bbox_h = ann['bbox']
        
        xc = (x_min + bbox_w / 2.0) / img_w
        yc = (y_min + bbox_h / 2.0) / img_h
        w_norm = bbox_w / img_w
        h_norm = bbox_h / img_h
        
        target_dict = train_stats if img_id in train_ids else val_stats
        target_dict['xc'].append(xc)
        target_dict['yc'].append(yc)
        target_dict['w'].append(w_norm)
        target_dict['h'].append(h_norm)
        
    return train_stats, val_stats


def save_individual_plots(json_path, output_dir, simsun_path, times_path):
    """
    将数据集的各项特征分布单独保存为独立的图片
    """
    # ★ 使用你满意的放大字号
    BASE_FONT_SIZE = 42
    
    if not os.path.exists(simsun_path): raise FileNotFoundError(f"找不到中文字体: {simsun_path}")
    if not os.path.exists(times_path): raise FileNotFoundError(f"找不到英文字体: {times_path}")

    # ★ 严格按照绝对路径加载字体，完全无视系统的缺失
    font_zh = fm.FontProperties(fname=simsun_path, size=BASE_FONT_SIZE)
    font_en = fm.FontProperties(fname=times_path, size=BASE_FONT_SIZE)
    font_ticks = fm.FontProperties(fname=times_path, size=BASE_FONT_SIZE - 2) # 刻度稍微小一点

    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['mathtext.fontset'] = 'stix' 

    print("正在加载并解析 JSON 数据...")
    train_stats, val_stats = load_and_process_data(json_path)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    datasets = [('train', '训练集', train_stats), ('val', '验证集', val_stats)]
    ACADEMIC_BLUE = '#1f77b4'
    
    # 恢复为你最原始的任务列表，不再加任何花哨的包裹
    plot_tasks = [
        ('center', '缺陷中心空间分布', '$y$'),
        ('size', '缺陷尺寸分布', '$h$'),
        ('x', '$x$轴坐标分布', 'Frequency'),
        ('y', '$y$轴坐标分布', 'Frequency'),
        ('h', '高度区间分布', 'Frequency'),
        ('w', '宽度区间分布', 'Frequency')
    ]

    for split_name, prefix_zh, stats in datasets:
        xc, yc = np.array(stats['xc']), np.array(stats['yc'])
        w, h = np.array(stats['w']), np.array(stats['h'])
        
        for task_id, title_zh, ylabel in plot_tasks:
            # ★ 采用放大的画布尺寸 (7.5, 6)
            fig, ax = plt.subplots(figsize=(7.5, 6), dpi=300)
            
            if task_id == 'center':
                ax.scatter(xc, yc, s=15, alpha=0.3, color=ACADEMIC_BLUE, edgecolors='none')
                ax.set_xlim(0, 1)
                ax.set_ylim(1, 0)
                # 使用明确的 fontproperties 绑定绝对路径字体
                ax.set_xlabel(f'{prefix_zh}{title_zh}', fontproperties=font_zh)
                ax.set_ylabel(ylabel, fontproperties=font_en)
            elif task_id == 'size':
                ax.scatter(w, h, s=15, alpha=0.3, color=ACADEMIC_BLUE, edgecolors='none')
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_xlabel(f'{prefix_zh}{title_zh}', fontproperties=font_zh)
                ax.set_ylabel(ylabel, fontproperties=font_en)
            else:
                # 直方图
                data_dict = {'x': xc, 'y': yc, 'w': w, 'h': h}
                data = data_dict[task_id]
                ax.hist(data, bins=50, color=ACADEMIC_BLUE, alpha=0.7, edgecolor='black', linewidth=1.5)
                ax.set_xlim(0, 1)
                ax.set_xlabel(f'{prefix_zh}{title_zh}', fontproperties=font_zh)
                ax.set_ylabel(ylabel, fontproperties=font_en)
            
            # 美化边框
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            ax.spines['left'].set_linewidth(1.5)
            ax.spines['bottom'].set_linewidth(1.5)
            ax.tick_params(width=1.5, length=6)
            
            # ★ 遍历每一个刻度，强行将字体绑定为本地的 Times New Roman
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontproperties(font_ticks)
            
            # 保存
            plt.tight_layout()
            save_path = os.path.join(output_dir, f'{split_name}_{task_id}.pdf')
            plt.savefig(save_path, bbox_inches='tight', dpi=600)
            plt.close()
            print(f"✅ 已保存单图: {save_path}")

if __name__ == "__main__":
    json_path = '/data/ZS/defect_dataset/0_defect_dataset_raw/paint_stripe/labels/train_val.json'
    output_dir = '/data/ZS/defect-vlm/output/figures/数据分布'
    
    simsun_font_path = '/data/ZS/defect-vlm/defect_vlm/paper_plots/fonts/simsun.ttc'
    times_font_path = '/data/ZS/defect-vlm/defect_vlm/paper_plots/fonts/times.ttf'
    
    save_individual_plots(json_path, output_dir, simsun_font_path, times_font_path)