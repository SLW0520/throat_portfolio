# Rationale-guided pair learning for pharyngeal/laryngeal tumor classification

这是一个从实验代码中提炼出的可公开展示版本。它把喉镜图像先转换为客观的文本描述，再用“同部位、不同诊断类别、视觉描述尽量不相似”的病例对构造比较监督，最后用教师生成的诊断理由训练 Qwen3-8B 的 4-bit QLoRA 学生模型。推理时只需要单病例的位置描述和图像描述；病例对与教师理由只在训练阶段使用。

> 公开仓库不包含患者数据、原始图像、API 返回的教师 JSONL、模型权重或实验输出。请只在获得数据授权的本地环境中运行训练和教师生成。

## 方法概览

![Framework](docs/framework.svg)

1. **Image-to-description**：用视觉语言模型生成只描述可见表现的文本，不生成良恶性诊断结论。示例脚本为 `scripts/generate_descriptions_glm.py`。
2. **Similarity-guided pair mining**：用中文 BERT 分别编码位置描述和图像描述；在 `1↔2`、`3↔4` 两个同解剖部位组内，先选位置相近的候选，再选图像描述相似度最低的异类病例。
3. **Teacher supervision**：教师为训练病例生成 `rationale / evidence / confusable_label / distinction`，结果以 JSONL 保存。`scripts/generate_teacher.py` 带有明确的数据外发确认开关。
4. **Pair + single rationale distillation**：训练集同时包含单病例和配对病例，损失为分类自回归损失与理由生成损失的加权和（默认 `λ=0.3`）；验证和测试只使用单病例。

论文中该主线的报告结果为 `Accuracy 80.81±2.31`、`Macro-F1 72.98±1.41`（三次独立运行的均值±标准差）。这些数字是论文记录，不代表本公开模板在未提供数据和权重时可以直接复现。

## 目录

```text
throat_portfolio/
├── src/bert_exp/       # 配对、数据集、QLoRA 训练与指标
├── src/throat_exp/     # Qwen/教师 API/结果写入的通用组件
├── scripts/            # 数据校验、配对、教师生成、主训练入口
├── configs/            # Pair+Single FT / Distill 配置
├── prompts/            # 分类、理由和教师提示词
├── baselines/duibi/    # I2D+BERT、I2D+MacBERT、BERT+DenseNet、BERT+Swin
├── data/               # 数据格式说明和脱敏示例
└── docs/framework.svg  # 方法框架图
```

历史输出、缓存、模型目录、五分类/旧 prompt、未使用的 prompt-tuning 试验、重复 seed 结果和 `__pycache__` 均未纳入。

## 使用方式

### 1. 安装并准备数据

```bash
cd /home/zy-4090-1/slw/throat_portfolio
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp data/splits_4class.example.csv data/splits_4class.csv  # 仅用于查看格式；正式运行请替换为授权数据
python3 scripts/validate_manifest.py data/splits_4class.csv
```

将 Qwen3-8B 放到 `models/Qwen3-8B`，或把配置中的 `model.path` 改为本地路径。不要把权重提交到 GitHub。

若需要从原始图片重新生成描述，可先准备包含 `图片` 列的 CSV，并运行：

```bash
python3 scripts/generate_descriptions_glm.py \
  --model-dir models/GLM-4.1V \
  --input data/raw_images.csv \
  --output data/image_descriptions.csv
```

该脚本只写入 `image_description` 文本列；随后按 `data/README.md` 的字段整理为训练 manifest。

### 2. 生成配对

```bash
python3 scripts/build_pairs.py \
  --model bert-base-chinese \
  --manifest data/splits_4class.csv \
  --output data/train_pairs_farthest_seed42.csv \
  --strategy farthest --seed 42
```

`farthest` 是论文主策略；`random` 和 `same_group_global_random` 可用于配对方式消融。BERT 向量缓存默认写入 `data/cache/`，已被 `.gitignore` 排除。

### 3. 生成教师理由

```bash
python3 scripts/generate_teacher.py \
  --modality language \
  --manifest data/splits_4class.csv \
  --output data/teacher_language_gpt55.jsonl \
  --yes-i-have-data-permission
```

脚本会交互式询问兼容 OpenAI API 的 endpoint、模型和密钥，并支持断点续跑。不要把密钥或教师输出提交到仓库。

### 4. 训练论文主方法

```bash
python3 scripts/train_pair_single_distill.py
```

训练配置在 `configs/text_pair_plus_single_distill_4class.yaml`，最佳 checkpoint 按验证集 Macro-F1 选择，测试集只在训练结束时评估。若只想展示没有理由蒸馏的配对训练：

```bash
python3 scripts/train_pair_single_ft.py
```

### 5. 运行代表性基线

基线不读取原始图像描述作为图文输入：文本基线使用 `位置描述+图像描述`，图文基线使用 `位置描述+原图`。

```bash
python3 baselines/duibi/run_text_bert.py
python3 baselines/duibi/run_text_macbert.py
python3 baselines/duibi/run_mm_densenet_bert.py
python3 baselines/duibi/run_mm_swin_bert.py
```

或一次运行四个基线：

```bash
python3 scripts/train_baselines.py
```

不需要模型权重即可运行轻量级配对逻辑测试：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## 数据与安全边界

- 只把经授权的数据放入本地 `data/` 和图像目录；仓库模板使用虚构示例文本。
- 图像描述 prompt 明确禁止输出诊断性结论，避免把标签泄漏给学生模型。
- 教师理由只用于训练；验证/测试流程不读取教师文件，也不构造病例对。
- 该代码用于研究型作品集展示，不是临床诊断软件。
