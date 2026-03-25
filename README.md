# 短文本摘要生成项目

基于 PyTorch + Hugging Face Transformers 的短文本摘要生成项目，使用 google/flan-t5-small 模型在 SAMSum 数据集上进行微调。

## 项目结构

```
short_text/
├── dataset.py      # 数据集加载和预处理模块
├── train.py        # 训练脚本
├── eval.py         # 评估脚本
├── infer.py        # 推理脚本
├── README.md       # 项目文档
└── outputs/        # 输出目录（训练后生成）
    ├── best_model/     # 最佳模型
    ├── final_model/    # 最终模型
    └── checkpoints/    # 训练检查点
```

## 设计思路

### 1. 为什么选择 SAMSum 数据集？

SAMSum (Samsung Summary) 是一个对话摘要数据集，非常适合短文本摘要任务，原因如下：

| 特性 | SAMSum | 说明 |
|------|--------|------|
| **文本长度** | 平均约100词 | 对话文本相对较短，符合"短文本"要求 |
| **摘要长度** | 平均约20词 | 摘要简洁，一句话概括核心内容 |
| **数据规模** | 约16k对话 | 规模适中，训练时间合理 |
| **数据质量** | 人工标注 | 高质量、一致性好的摘要标签 |
| **任务匹配** | 对话→摘要 | 真实场景应用，有实际价值 |

与其他数据集对比：
- **CNN/DailyMail**: 新闻文章较长（平均700+词），不适合短文本任务
- **XSum**: BBC新闻摘要，文本仍然偏长
- **Gigaword**: 新闻标题生成，但数据较老且格式单一

### 2. 为什么选择 google/flan-t5-small？

| 特性 | 说明 |
|------|------|
| **模型大小** | 60M参数，适合快速训练和部署 |
| **预训练质量** | FLAN版本经过指令微调，摘要能力更强 |
| **架构优势** | T5是encoder-decoder架构，天生适合seq2seq任务 |
| **社区支持** | Hugging Face原生支持，文档完善 |

### 3. 训练超参数选择

```python
# 核心超参数及选择原因
batch_size = 8           # 平衡GPU显存和训练稳定性
learning_rate = 5e-5     # T5微调的标准学习率，避免过拟合
num_epochs = 3           # 数据集规模适中，3轮足够收敛
warmup_ratio = 0.1       # 预热阶段帮助模型稳定
weight_decay = 0.01      # 正则化，防止过拟合
max_grad_norm = 1.0      # 梯度裁剪，防止梯度爆炸
```

**学习率选择理由**：
- T5原论文推荐 5e-5 或 1e-4
- 对于小模型和数据集，5e-5 更稳定
- 过高会导致训练不稳定，过低收敛太慢

**Epoch数量选择理由**：
- SAMSum 约14k训练样本，batch_size=8，每epoch约1800步
- 3个epoch约5400步，足够模型学习
- 过多epoch可能导致过拟合

### 4. 数据预处理流程

```
原始对话文本
    ↓
添加任务前缀 "summarize: "
    ↓
Tokenizer编码 (max_length=512)
    ↓
Padding到统一长度
    ↓
创建Labels (padding位置设为-100)
```

**关键点**：
- 训练和推理使用完全相同的前处理流程
- Labels中的padding token设为-100，计算loss时自动忽略
- 使用"summarize: "前缀是T5模型的标准做法

### 5. 生成策略

```python
# 推理时使用的生成参数
num_beams = 4            # Beam Search，平衡质量和速度
length_penalty = 2.0     # 鼓励稍长的摘要，避免过短
max_length = 64          # 限制摘要长度
no_repeat_ngram_size = 2 # 避免重复
early_stopping = True    # Beam搜索提前结束
```

## 环境要求

```bash
# Python 3.8+
pip install torch transformers datasets rouge-score tqdm numpy
```

## 快速开始

### 1. 训练模型

```bash
# 基础训练
python train.py

# 自定义参数训练
python train.py \
    --batch_size 8 \
    --learning_rate 5e-5 \
    --num_epochs 3 \
    --output_dir ./outputs
```

### 2. 评估模型

```bash
# 评估最佳模型
python eval.py --model_path ./outputs/best_model

# 评估并保存结果
python eval.py \
    --model_path ./outputs/best_model \
    --output_file results.json
```

### 3. 推理使用

```bash
# 交互模式
python infer.py --model_path ./outputs/best_model --interactive

# 单个文本
python infer.py --model_path ./outputs/best_model --text "Your text here"

# 批量处理
python infer.py \
    --model_path ./outputs/best_model \
    --input_file inputs.txt \
    --output_file outputs.txt
```

### 4. 启动 Web API

直接使用现有的 conda `yolov11` 环境，不创建新的虚拟环境：

```bash
conda activate yolov11
pip install fastapi uvicorn
python api.py --model_path ./outputs/best_model --host 0.0.0.0 --port 8000
```

启动后可使用以下入口：

- `GET /health`：检查服务与模型是否正常加载
- `POST /summarize`：单条文本摘要
- `POST /summarize/batch`：批量摘要（新增功能，适合一次处理多条短文本）
- `GET /docs`：Swagger API 文档
- `GET /`：浏览器交互式摘要页面

单条摘要请求示例：

```bash
curl -X POST "http://127.0.0.1:8000/summarize" \
    -H "Content-Type: application/json" \
    -d "{\"text\": \"John: Are you free tonight?\\nSarah: Yes, after 8 PM.\\nJohn: Great, let's meet for dinner.\"}"
```

返回示例：

```json
{
    "summary": "John and Sarah plan to meet for dinner tonight.",
    "stats": {
        "input_length": 79,
        "summary_length": 46,
        "compression_ratio": 0.5823
    },
    "generation_config": {
        "max_length": 64,
        "num_beams": 4,
        "length_penalty": 2.0,
        "early_stopping": true,
        "no_repeat_ngram_size": 2
    }
}
```

批量摘要请求示例：

```bash
curl -X POST "http://127.0.0.1:8000/summarize/batch" \
    -H "Content-Type: application/json" \
    -d "{\"texts\": [\"Tom: Please send the file today.\\nAmy: Sure, I will send it before 5 PM.\", \"The meeting starts at 3 PM and will focus on project risks and timeline updates.\"], \"batch_size\": 2}"
```

## 代码说明

### dataset.py

- `SAMSumDataset`: SAMSum数据集加载类
- `get_tokenizer()`: 获取T5 tokenizer
- `create_dataloaders()`: 创建训练/验证/测试数据加载器

### train.py

- 支持命令行参数配置
- 使用AdamW优化器
- 支持linear/cosine学习率调度
- 自动保存最佳模型和检查点
- 记录训练历史

### eval.py

- 计算ROUGE-1/2/L指标
- 支持限制评估样本数量
- 输出详细评估结果

### infer.py

- `SummaryGenerator`: 摘要生成器类
- 支持单文本和批量推理
- 支持交互模式

### api.py

- 基于 FastAPI 提供 Web API 服务
- 支持单条摘要、批量摘要和健康检查
- 自带 Swagger 文档和简单网页调试界面

## 预期结果

在SAMSum测试集上，预期ROUGE分数：

| 指标 | 预期范围 |
|------|----------|
| ROUGE-1 | 42-46 |
| ROUGE-2 | 20-24 |
| ROUGE-L | 39-43 |

*注：实际结果取决于训练配置和硬件*

## 注意事项

1. **显存要求**: flan-t5-small约需4GB显存进行训练
2. **数据下载**: 首次运行会自动下载SAMSum数据集
3. **环境兼容**: 使用conda yolov11环境，不会破坏现有环境

## 常见问题

**Q: 训练时出现CUDA out of memory?**
A: 减小batch_size，如改为4或2

**Q: 如何使用自己的数据集?**
A: 修改dataset.py中的数据加载逻辑，保持相同的字段名

**Q: 生成结果不理想?**
A: 尝试调整num_beams、length_penalty参数，或增加训练epoch
