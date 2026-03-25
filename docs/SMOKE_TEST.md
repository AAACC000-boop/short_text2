# 烟雾测试指南

本文档详细说明如何对 `infer.py` 和 `api.py` 进行轻量级烟雾测试，在不依赖完整模型训练的前提下验证项目关键入口没有明显工程问题。

## 目录

- [测试原则](#测试原则)
- [环境准备](#环境准备)
- [infer.py 烟雾测试](#inferpy-烟雾测试)
- [api.py 烟雾测试](#apipy-烟雾测试)
- [本地运行测试](#本地运行测试)
- [CI 集成](#ci-集成)
- [常见问题](#常见问题)

---

## 测试原则

### 什么是烟雾测试？

烟雾测试（Smoke Test）是一种轻量级的验证测试，目的是：

1. **快速验证**：确认核心功能可以正常启动和运行
2. **早期发现**：在深入测试前发现明显的工程问题
3. **资源友好**：不需要完整训练或大量计算资源

### 本项目烟雾测试策略

| 策略 | 说明 |
|------|------|
| **不跑训练** | 使用预训练模型 `google/flan-t5-small`，无需训练 |
| **CPU 运行** | 所有测试在 CPU 上运行，无需 GPU |
| **最小推理** | 使用 `num_beams=1`（贪婪搜索）加速推理 |
| **短文本** | 使用短输入文本，减少处理时间 |
| **Mock 服务** | API 测试使用 `TestClient`，无需启动真实服务器 |

---

## 环境准备

### 使用现有 conda 环境

```bash
# 激活 yolov11 环境
conda activate yolov11

# 安装测试依赖
pip install pytest pytest-asyncio

# 验证安装
python -c "import pytest; print(f'pytest version: {pytest.__version__}')"
```

### 依赖检查

```bash
# 检查核心依赖
python -c "
import torch
import transformers
import fastapi

print(f'torch: {torch.__version__}')
print(f'transformers: {transformers.__version__}')
print(f'fastapi: {fastapi.__version__}')
"
```

---

## infer.py 烟雾测试

### 测试目标

验证推理模块的以下功能：

1. 模型加载与初始化
2. 文本预处理
3. 单文本生成
4. 批量文本生成
5. 生成配置与统计信息

### 测试用例详解

#### 1. 模块导入测试

**目的**：验证 `infer.py` 可以正常导入

```python
def test_import_infer_module():
    """测试 infer 模块可以正常导入"""
    from infer import SummaryGenerator
    assert SummaryGenerator is not None
```

**验证点**：
- 无导入错误
- `SummaryGenerator` 类存在

#### 2. 模型初始化测试

**目的**：验证模型可以正确加载

```python
def test_summary_generator_init_with_base_model():
    """测试使用基础模型初始化 SummaryGenerator"""
    from infer import SummaryGenerator
    
    generator = SummaryGenerator(
        model_path="google/flan-t5-small",  # 使用预训练模型
        device="cpu",                        # 强制 CPU
        max_source_length=128,               # 缩短输入长度
        max_target_length=32                 # 缩短输出长度
    )
    
    # 验证初始化参数
    assert generator.device == "cpu"
    assert generator.max_source_length == 128
    assert generator.max_target_length == 32
    
    # 验证模型和分词器已加载
    assert generator.model is not None
    assert generator.tokenizer is not None
```

**轻量化技巧**：
- 使用 `google/flan-t5-small` 而非训练后的模型
- 设置 `device="cpu"` 避免 GPU 依赖
- 缩短 `max_source_length` 和 `max_target_length`

#### 3. 文本预处理测试

**目的**：验证预处理逻辑正确添加任务前缀

```python
def test_preprocess_text():
    """测试文本预处理添加正确的前缀"""
    from infer import SummaryGenerator
    
    generator = SummaryGenerator(
        model_path="google/flan-t5-small",
        device="cpu"
    )
    
    text = "This is a test dialogue."
    processed = generator.preprocess_text(text)
    
    # T5 模型需要 "summarize: " 前缀
    assert processed.startswith("summarize: ")
    assert "This is a test dialogue." in processed
```

**验证点**：
- 自动添加 `summarize: ` 前缀
- 原始文本保持不变

#### 4. 单文本生成测试（核心）

**目的**：验证推理功能正常工作

```python
def test_generate_single_text():
    """测试单文本生成（轻量级）"""
    from infer import SummaryGenerator
    
    # 关键：使用 num_beams=1 加速
    generator = SummaryGenerator(
        model_path="google/flan-t5-small",
        device="cpu",
        max_source_length=128,
        max_target_length=16,
        num_beams=1  # 贪婪搜索，最快
    )
    
    text = "John: Hello! Sarah: Hi there!"
    summary = generator.generate(
        text,
        max_target_length=16,
        num_beams=1
    )
    
    # 验证输出
    assert isinstance(summary, str)
    assert len(summary) > 0
```

**轻量化技巧**：
| 参数 | 常规值 | 测试值 | 原因 |
|------|--------|--------|------|
| `num_beams` | 4 | 1 | 贪婪搜索比 beam search 快 4 倍 |
| `max_target_length` | 64 | 16 | 减少生成 token 数 |
| `max_source_length` | 512 | 128 | 减少编码时间 |

#### 5. 批量生成测试

**目的**：验证批量推理功能

```python
def test_generate_batch_texts():
    """测试批量文本生成（轻量级）"""
    from infer import SummaryGenerator
    
    generator = SummaryGenerator(
        model_path="google/flan-t5-small",
        device="cpu",
        max_source_length=128,
        max_target_length=16,
        num_beams=1
    )
    
    texts = [
        "John: Hello!",
        "Sarah: Hi there!"
    ]
    
    summaries = generator.generate_batch(
        texts,
        batch_size=2,
        max_target_length=16,
        num_beams=1
    )
    
    # 验证输出
    assert len(summaries) == 2
    assert all(isinstance(s, str) for s in summaries)
    assert all(len(s) > 0 for s in summaries)
```

#### 6. 生成配置测试

**目的**：验证配置参数正确传递

```python
def test_get_generation_config():
    """测试生成配置生成"""
    from infer import SummaryGenerator
    
    generator = SummaryGenerator(
        model_path="google/flan-t5-small",
        device="cpu",
        max_target_length=64,
        num_beams=4,
        length_penalty=2.0
    )
    
    config = generator.get_generation_config()
    
    assert config["max_length"] == 64
    assert config["num_beams"] == 4
    assert config["length_penalty"] == 2.0
    assert config["early_stopping"] is True
```

#### 7. 统计信息测试

**目的**：验证统计计算正确

```python
def test_get_summary_stats():
    """测试摘要统计计算"""
    from infer import SummaryGenerator
    
    text = "This is a long input text for testing."
    summary = "Short summary."
    
    stats = SummaryGenerator.get_summary_stats(text, summary)
    
    assert stats["input_length"] == len(text)
    assert stats["summary_length"] == len(summary)
    assert 0 < stats["compression_ratio"] < 1
```

---

## api.py 烟雾测试

### 测试目标

验证 API 模块的以下功能：

1. FastAPI 应用创建
2. 请求模型验证
3. 服务配置
4. API 端点响应

### 测试用例详解

#### 1. 模块导入测试

```python
def test_import_api_module():
    """测试 api 模块可以正常导入"""
    from api import app, service, SummaryRequest, BatchSummaryRequest
    assert app is not None
    assert service is not None
    assert SummaryRequest is not None
    assert BatchSummaryRequest is not None
```

#### 2. 请求模型验证测试

**目的**：验证 Pydantic 模型正确验证输入

```python
def test_summary_request_validation():
    """测试 SummaryRequest 模型验证"""
    from api import SummaryRequest
    from pydantic import ValidationError
    
    # 有效请求
    valid_request = SummaryRequest(text="Test text")
    assert valid_request.text == "Test text"
    assert valid_request.max_target_length is None
    
    # 无效请求：空文本
    with pytest.raises(ValidationError):
        SummaryRequest(text="")

def test_batch_summary_request_validation():
    """测试 BatchSummaryRequest 模型验证"""
    from api import BatchSummaryRequest
    from pydantic import ValidationError
    
    # 有效请求
    valid_request = BatchSummaryRequest(texts=["Text 1", "Text 2"])
    assert len(valid_request.texts) == 2
    assert valid_request.batch_size == 4  # 默认值
    
    # 无效请求：空列表
    with pytest.raises(ValidationError):
        BatchSummaryRequest(texts=[])
    
    # 无效请求：超过最大数量
    with pytest.raises(ValidationError):
        BatchSummaryRequest(texts=["Test"] * 50)
```

#### 3. 服务配置测试

```python
def test_generator_service_configure():
    """测试 GeneratorService 配置"""
    from api import GeneratorService
    
    service = GeneratorService()
    service.configure(model_path="google/flan-t5-small", device="cpu")
    
    assert service.model_path == "google/flan-t5-small"
    assert service.device == "cpu"

def test_generator_service_get_generator():
    """测试 GeneratorService 生成器获取（单例模式）"""
    from api import GeneratorService
    
    service = GeneratorService()
    service.configure(model_path="google/flan-t5-small", device="cpu")
    
    generator = service.get_generator()
    assert generator is not None
    
    # 验证单例：多次获取返回同一实例
    generator2 = service.get_generator()
    assert generator is generator2
```

#### 4. API 端点测试（使用 TestClient）

**目的**：验证 API 端点正确响应

```python
from fastapi.testclient import TestClient

@pytest.fixture
def test_client():
    """创建测试客户端"""
    from api import app, service
    
    # 配置服务使用预训练模型
    service.configure(model_path="google/flan-t5-small", device="cpu")
    
    # TestClient 不会真正启动服务器
    with TestClient(app) as client:
        yield client

def test_health_endpoint(test_client):
    """测试 /health 端点"""
    response = test_client.get("/health")
    assert response.status_code == 200
    
    data = response.json()
    assert data["status"] == "ok"
    assert "model" in data

def test_summarize_endpoint(test_client):
    """测试 /summarize 端点"""
    response = test_client.post(
        "/summarize",
        json={"text": "John: Hello! Sarah: Hi there!"}
    )
    assert response.status_code == 200
    
    data = response.json()
    assert "summary" in data
    assert "stats" in data
    assert "generation_config" in data

def test_summarize_batch_endpoint(test_client):
    """测试 /summarize/batch 端点"""
    response = test_client.post(
        "/summarize/batch",
        json={
            "texts": ["Hello world!", "This is a test."],
            "batch_size": 2
        }
    )
    assert response.status_code == 200
    
    data = response.json()
    assert "count" in data
    assert "items" in data
    assert data["count"] == 2

def test_summarize_endpoint_validation_error(test_client):
    """测试 /summarize 端点验证错误"""
    response = test_client.post(
        "/summarize",
        json={"text": ""}  # 空文本应该被拒绝
    )
    assert response.status_code == 422  # Validation Error

def test_index_endpoint(test_client):
    """测试 / 端点返回 HTML"""
    response = test_client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
```

**TestClient 优势**：
- 无需启动真实服务器
- 测试速度快
- 可以测试异常情况

---

## 本地运行测试

### 运行所有测试

```bash
# 激活环境
conda activate yolov11

# 运行所有烟雾测试
python -m pytest tests/smoke_test.py -v
```

### 运行特定测试类

```bash
# 只测试 infer.py 相关
python -m pytest tests/smoke_test.py -v -k "TestInferModule"

# 只测试 api.py 相关
python -m pytest tests/smoke_test.py -v -k "TestApiModule"

# 只测试 API 端点
python -m pytest tests/smoke_test.py -v -k "TestApiEndpoints"
```

### 运行单个测试

```bash
# 运行特定测试
python -m pytest tests/smoke_test.py -v -k "test_generate_single_text"

# 带详细输出
python -m pytest tests/smoke_test.py -v -s -k "test_generate_single_text"
```

### 调试模式

```bash
# 进入调试模式（失败时停止）
python -m pytest tests/smoke_test.py -v -x --pdb

# 显示打印输出
python -m pytest tests/smoke_test.py -v -s
```

### 预期输出

```
================================ test session starts =================================
platform win32 -- Python 3.10.16, pytest-9.0.2
rootdir: D:\Workspace\bz\glm5\short_text2
configfile: pytest.ini
plugins: asyncio-1.3.0

tests/smoke_test.py::TestDatasetModule::test_import_dataset_module PASSED
tests/smoke_test.py::TestDatasetModule::test_get_tokenizer PASSED
...
tests/smoke_test.py::TestInferModule::test_generate_single_text PASSED
tests/smoke_test.py::TestApiEndpoints::test_health_endpoint PASSED
...

================================ 27 passed in 45.23s ================================
```

---

## CI 集成

### GitHub Actions 配置

测试在 CI 中自动运行，配置见 [.github/workflows/ci.yml](.github/workflows/ci.yml)：

```yaml
smoke-test:
  name: Smoke Tests
  runs-on: ubuntu-latest
  timeout-minutes: 30
  needs: lint
  
  steps:
    - name: Run smoke tests
      run: |
        python -m pytest tests/smoke_test.py -v --tb=short -x
```

### CI 优化策略

| 策略 | 配置 | 效果 |
|------|------|------|
| CPU PyTorch | `pip install torch --index-url https://download.pytorch.org/whl/cpu` | 减少下载大小 |
| 模型缓存 | `~/.cache/huggingface` | 避免重复下载模型 |
| 超时控制 | `timeout-minutes: 30` | 防止无限等待 |

---

## 常见问题

### Q1: 测试时模型下载很慢怎么办？

**A**: CI 中使用缓存，本地可以预下载：

```bash
# 预下载模型
python -c "
from transformers import T5ForConditionalGeneration, T5Tokenizer
T5Tokenizer.from_pretrained('google/flan-t5-small')
T5ForConditionalGeneration.from_pretrained('google/flan-t5-small')
"
```

### Q2: 测试内存不足怎么办？

**A**: 减少批量大小和序列长度：

```python
generator = SummaryGenerator(
    model_path="google/flan-t5-small",
    device="cpu",
    max_source_length=64,   # 进一步缩短
    max_target_length=8,    # 进一步缩短
    num_beams=1
)
```

### Q3: 如何添加新的测试用例？

**A**: 在 `tests/smoke_test.py` 中添加：

```python
class TestNewFeature:
    """新功能测试"""
    
    def test_new_functionality(self):
        """测试新功能"""
        # 测试代码
        pass
```

### Q4: TestClient 和真实服务器有什么区别？

| 特性 | TestClient | 真实服务器 |
|------|------------|------------|
| 启动速度 | 毫秒级 | 秒级 |
| 端口占用 | 无 | 需要端口 |
| 并发测试 | 不支持 | 支持 |
| 适用场景 | 单元测试 | 集成测试 |

### Q5: 如何测试真实 API 服务器？

```bash
# 启动服务器
python api.py --model_path google/flan-t5-small --device cpu --port 8000 &

# 等待启动
sleep 30

# 测试端点
curl http://localhost:8000/health
curl -X POST http://localhost:8000/summarize \
    -H "Content-Type: application/json" \
    -d '{"text": "Hello world!"}'
```

---

## 测试覆盖率

当前烟雾测试覆盖的功能：

| 模块 | 覆盖功能 | 测试数量 |
|------|----------|----------|
| `dataset.py` | 导入、Tokenizer | 3 |
| `infer.py` | 初始化、预处理、生成、配置、统计 | 9 |
| `api.py` | 导入、验证、配置、端点 | 11 |
| `train.py` | 导入、随机种子 | 2 |
| `eval.py` | 导入、ROUGE | 2 |

**总计**: 27 个测试用例

---

## 附录：完整测试文件

测试文件位于: [tests/smoke_test.py](tests/smoke_test.py)
