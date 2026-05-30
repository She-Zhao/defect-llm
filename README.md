# Defect VLM 缺陷检测项目

## 项目简介

本项目聚焦于工业缺陷检测中的视觉语言模型（VLM）与级联检测（Cascade Detection）融合方案。项目目标是构建一套从数据预处理、提示词工程、API 打标、VLM 推理、YOLO 检测到半监督数据飞轮的完整研发流程。

主要功能包括：
- 多源缺陷图像与区域候选框数据预处理
- 将缺陷检测任务转换为 VLM 可处理的多图多通道推理输入
- 通过 LLM / VLM API 生成高质量打标数据集
- YOLO 目标检测结果与 VLM 判断结果进行融合、评估与阈值过滤
- 半监督与数据飞轮训练流程探索

---

## 目录结构

```text
├── main.py                  # 简单入口示例脚本
├── pyproject.toml           # 项目配置与依赖
├── requirements.txt         # 备用依赖列表
├── README.md                # 本说明文档
├── defect_vlm/              # 核心源码包
│   ├── cascade/             # 级联检测、VLM 输入构造与推理脚本
│   ├── core/                # 通用核心组件与算法实现
│   ├── data_preprocess/     # 数据预处理与转换脚本
│   ├── flywheel/            # 半监督 / 数据飞轮相关流程
│   ├── flywheel_data/       # 飞轮数据处理与转换脚本
│   ├── module/              # 模型与网络定义
│   ├── multi_stream/        # 多流 YOLO 推理与融合评估
│   ├── paper_plots/         # 论文绘图与分析脚本
│   ├── pe/                  # 提示词工程与 SFT 数据构建
│   ├── sandbox/             # 实验、调试与临时代码
│   ├── semi/                # 半监督相关脚本
│   ├── sft/                 # MS-Swift 数据集转换与构建
│   ├── tools/               # 独立工具脚本
│   └── utils/               # 工具函数与配置管理
├── scripts/                 # 运行与训练脚本
├── label/                   # 标签与数据集结构示例
└── output/                  # 训练/推理结果输出目录
```

> 说明：仓库当前主要以 `defect_vlm/` 为核心代码包，`legacy/` 目录保留历史脚本，`label/` 与 `output/` 为数据与结果存储位置。

---

## 环境要求与安装

推荐 Python 3.10 及以上。项目依赖写在 `pyproject.toml` 中，关键依赖如下：

- `matplotlib>=3.10.8`
- `opencv-python>=4.12.0.88`
- `pillow>=12.0.0`
- `requests>=2.32.5`
- `tqdm>=4.67.1`

安装方式：

```powershell
python -m pip install -U pip
python -m pip install -r requirements.txt
```

或者使用 `pyproject.toml`：

```powershell
python -m pip install -e .
```

如果你使用虚拟环境，请先激活：

```powershell
& .\.venv\Scripts\Activate.ps1
```

---

## 快速上手

### 1. 数据预处理

一般 workflow 为：

1. 原始标注转换为 COCO/YOLO 格式
2. 划分训练集与验证集
3. 将灰度图拼接为伪 BGR 图像
4. 从标注中提取正/负样本
5. 生成 VLM 输入及 MS-Swift 推理数据集

常用脚本：

- `defect_vlm/data_preprocess/label_converter/` — 多种标注格式转 COCO
- `defect_vlm/data_preprocess/split_train_val_coco.py` — COCO 数据集切分
- `defect_vlm/data_preprocess/concat_image.py` — 单通道拼接为 3 通道
- `defect_vlm/data_preprocess/get_positive_bbox_from_gt.py` — 提取正样本
- `defect_vlm/data_preprocess/get_negative_bbox_from_gt.py` — 提取负样本
- `defect_vlm/data_preprocess/get_rectification_bbox_from_gt.py` — 提取校准负样本
- `defect_vlm/data_preprocess/composite_images_from_gt.py` — 构造全局与局部拼图

示例命令：

```powershell
python defect_vlm/data_preprocess/concat_image.py --input-dir data/raw --output-dir data/rgb
python defect_vlm/data_preprocess/split_train_val_coco.py --coco-json data/annotations.json --out-dir data/split
```

### 2. 提示词工程与 API 打标

该项目支持将多图多模态缺陷检测任务构建为 LLM/VLM 打标流程，典型脚本包括：

- `defect_vlm/pe/call_api.py` — 批量调用接口、异步控制、断点续跑
- `defect_vlm/pe/build_api_request_teacher.py` — 构建教师模型 API 请求
- `defect_vlm/pe/build_api_request_student.py` — 构建学生模型 API 请求
- `defect_vlm/pe/split_api_reponse_tea.py` / `split_api_reponse_stu.py` — 解析并筛选 API 返回结果
- `defect_vlm/pe/clean_sft_dataset.py` — 清洗生成的 SFT 训练数据
- `defect_vlm/pe/sample_test_from_val.py` — 从验证集生成抽样测试集

### 3. 级联检测与 VLM 推理

核心级联流程集中在 `defect_vlm/cascade/`：

- `infer_yolo.py` — 多流 YOLO 推理
- `build_vlm_message.py` — 将 YOLO 结果与图像构建为 VLM 消息输入
- `batch_infer_preds_vllm.py` / `batch_infer_preds_probs.py` — 批量推理并保存结果
- `exp1_cascade_metrics.py` — 级联结果指标计算

推荐流程：先运行 YOLO 推理，保存候选框 JSON，然后构造 VLM 输入并进行批量推理。

### 4. 多流融合与评估

多流融合相关代码在 `defect_vlm/multi_stream/`：

- `convert_official_to_custom.py` — 将官方 YOLO 输出转为自定义融合格式
- `decision_fusion.py` — soft-NMS / 决策融合
- `compute_fusion_metric.py` — 融合结果评估
- `inference_official.py` — 官方 PR/Map 评估（推荐仅用于指标计算）

建议评估策略：

1. 先使用官方推理脚本获取标准 mAP
2. 转换成自定义 JSON 格式
3. 使用融合脚本生成最终融合结果
4. 用融合评估脚本计算 mAP@0.5、mAP@0.75、mAP@[0.5:0.95]

---

## 当前功能与进度

### 已实现
- 数据预处理脚本：COCO 转换、数据集切分、灰度图拼接、正/负样本提取、复合图像构造
- 提示词工程脚本：多图提示词构建、API 请求生成、API 返回过滤、错误样本重试、SFT 数据构造
- 训练与评估脚本：MS-Swift 数据集转换、推理结果保存、混淆矩阵与指标计算、模型效果分析
- 级联检测：多流 YOLO 推理、NMS 融合、VLM 输入构造、logits 指标计算
- 半监督与飞轮：批量推理、决策融合、阈值过滤、VLM 判断结果提取与过滤

### 进行中 / 待完善
- 数据飞轮：阶段性阈值过滤、迭代半监督训练、EMA 融合、连续迭代推理
- 代码清理：部分实验脚本仍保留在 `legacy/` 或 `sandbox/` 中，后续可进一步整理

---

## 常见脚本说明

### Python 入口

`main.py` 为一个简单入口示例：

```powershell
python main.py
```

### 训练脚本

项目中 `scripts/` 目录包含训练启动脚本，可根据实际环境改写。

### 级联与融合执行示例

```powershell
python defect_vlm/cascade/infer_yolo.py --config config/your_config.yaml --out-dir outputs/yolo_preds
python defect_vlm/cascade/build_vlm_message.py --data-root data/your_dataset --input-json outputs/yolo_preds/fusion.json --output-jsonl outputs/vlm_input.jsonl --prompt-json config/prompt.json --prompt-idx 0
python defect_vlm/cascade/batch_infer_preds_vllm.py --input-path outputs/vlm_input.jsonl --output-path outputs/vlm_out.jsonl --model-path models/vllm
```

> 说明：具体命令参数请参照各脚本内部的 `argparse` 描述。

---

## 贡献与扩展

欢迎在此基础上继续完善：

- 补充更完整的提示词模板与多轮对话策略
- 将打标流程适配更多 VLM / LLM API
- 增加模型融合策略与实例级别权重机制
- 提炼飞轮迭代流程，完成多轮半监督训练

如果你要贡献代码，建议先阅读 `defect_vlm/` 目录下的脚本，按照当前目录结构扩展新模块，避免将新逻辑直接添加到 `legacy/` 或 `sandbox/`。

---

## 附录

- `pyproject.toml`：项目元数据与依赖定义
- `requirements.txt`：辅助依赖安装列表
- `README.md`：当前文档

如需了解某个脚本的参数与行为，请直接打开对应 Python 文件查看 `argparse` 定义。