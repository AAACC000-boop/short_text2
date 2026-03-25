# CI 烟雾测试指南

## 概述

本文档描述了针对 `infer.py` 和 `api.py` 的轻量级烟雾测试方案。这些测试旨在验证代码的关键入口没有明显的工程问题，不依赖训练好的模型或完整的数据集。

## 测试策略

### 核心原则
1. **不依赖训练好的模型**：使用 Hugging Face 上的基础模型 (`google/flan-t5-small`)
2. **不跑完整训练**：只验证推理和API服务
3. **快速反馈**：每个测试控制在5分钟以内
4. **最小依赖**：只测试核心功能路径

### infer.py 测试点

| 测试项 | 测试方法 | 预期结果 |
|--------|----------|----------|
| 模块导入 | `from infer import SummaryGenerator` | 导入成功，无异常 |
| 类初始化 | `SummaryGenerator(model_path='google/flan-t5-small', device='cpu')` | 对象创建成功，模型加载 |
| 单文本生成 | `generator.generate(test_text)` | 返回非空字符串摘要 |
| 批量生成 | `generator.generate_batch([text1, text2], batch_size=2)` | 返回对应数量的摘要列表 |
| 命令行调用 | `python infer.py --model_path google/flan-t5-small --text "test text" --device cpu` | 程序正常退出，输出摘要 |

### api.py 测试点

| 测试项 | 测试方法 | 预期结果 |
|--------|----------|----------|
| FastAPI应用初始化 | 导入 `app` 对象 | `app.title`, `app.version` 可访问 |
| 健康检查端点 | `GET /health` | 返回 200 OK 和模型信息 |
| 根路径 | `GET /` | 返回 200 OK 和 HTML页面 |
| 单条摘要 | `POST /summarize` with JSON body | 返回 200 OK 和摘要结果 |
| 批量摘要 | `POST /summarize/batch` with JSON body | 返回 200 OK 和批量结果 |

## 本地运行烟雾测试

### 环境准备

```bash
# 使用 conda yolov11 环境（不新建环境）
conda activate yolov11

# 安装依赖
pip install -r requirements.txt
```

### 运行 infer.py 测试

```bash
# 测试1：快速导入和初始化
python -c "
import sys
sys.path.insert(0, '.')
from infer import SummaryGenerator

generator = SummaryGenerator(
    model_path='google/flan-t5-small',
    device='cpu'
)
print('✅ SummaryGenerator 初始化成功')
"

# 测试2：完整功能测试
python -c "
import sys
sys.path.insert(0, '.')
from infer import SummaryGenerator

generator = SummaryGenerator(
    model_path='google/flan-t5-small',
    device='cpu',
    max_source_length=128,
    max_target_length=32
)

# 单文本测试
text = 'John: Let us meet at 3 PM. Sarah: Sure, where? John: At the coffee shop.'
summary = generator.generate(text)
print(f'✅ 摘要生成成功: {summary}')

# 批量测试
texts = [
    'A: Can you send me the file? B: Yes, I will send it soon.',
    'The meeting will start at 10 AM tomorrow. Please be on time.'
]
summaries = generator.generate_batch(texts, batch_size=2)
print(f'✅ 批量摘要生成成功，共 {len(summaries)} 条')
"

# 测试3：命令行接口
python infer.py --model_path google/flan-t5-small --text "This is a command line test message." --device cpu
```

### 运行 api.py 测试

```bash
# 测试1：API导入测试
python -c "
import sys
sys.path.insert(0, '.')
from api import app, service

print(f'✅ FastAPI 应用加载成功: {app.title} v{app.version}')
"

# 测试2：完整端点测试
python -c "
import sys
sys.path.insert(0, '.')
from api import app, service
from fastapi.testclient import TestClient

# 配置服务
service.configure(model_path='google/flan-t5-small', device='cpu')

client = TestClient(app)

# 健康检查
response = client.get('/health')
assert response.status_code == 200
print('✅ 健康检查端点正常')

# 单条摘要
response = client.post('/summarize', json={
    'text': 'Tom: Hey, how is the project going? Jerry: It is going well, we should finish on time.'
})
assert response.status_code == 200
print(f'✅ 单条摘要端点正常: {response.json()['summary']}')

# 批量摘要
response = client.post('/summarize/batch', json={
    'texts': [
        'First message to summarize.',
        'Second message that needs summarization.'
    ],
    'batch_size': 2
})
assert response.status_code == 200
print(f'✅ 批量摘要端点正常，共 {response.json()['count']} 条结果')
"
```

## CI/CD 中的测试执行

GitHub Actions 中会自动执行以下测试：

1. **代码质量检查**：flake8, black, isort, mypy
2. **推理模块测试**：SummaryGenerator 类功能
3. **API服务测试**：所有端点的集成测试
4. **数据集测试**：数据集加载功能验证
5. **兼容性测试**：多 Python 版本兼容性

## 故障排查

### 常见问题

1. **模型下载失败**：
   - 检查网络连接
   - 确认 Hugging Face Hub 可访问
   - 增加超时设置

2. **依赖安装失败**：
   - 检查 `requirements.txt` 版本兼容性
   - 尝试使用 `--upgrade-strategy eager`
   - 确认 Python 版本支持

3. **测试超时**：
   - 模型首次下载可能需要较长时间
   - 检查缓存是否正确配置
   - 可考虑增加超时时间

## 扩展测试建议

如果需要更全面的测试，可以考虑：

```bash
# 使用 pytest 运行更结构化的测试
# 创建 tests 目录和测试文件后运行
pytest tests/ -v --timeout=60
```