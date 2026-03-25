# CI/CD 配置指南

本文档详细说明 GitHub Actions CI 流水线的配置、策略和使用方法。

## 目录

- [工作流概览](#工作流概览)
- [缓存策略](#缓存策略)
- [超时策略](#超时策略)
- [失败策略](#失败策略)
- [Smoke Test 说明](#smoke-test-说明)
- [本地运行测试](#本地运行测试)
- [故障排查](#故障排查)

## 工作流概览

CI 流水线定义在 `.github/workflows/ci.yml`，包含以下任务：

| 任务 | 目的 | 预计耗时 |
|------|------|----------|
| `lint-and-typecheck` | 代码风格检查和类型检查 | ~2-3 分钟 |
| `import-check` | 验证所有模块可正常导入 | ~3-5 分钟 |
| `smoke-test` | 轻量级功能测试 | ~5-10 分钟 |
| `structure-check` | 项目结构验证 | ~1 分钟 |
| `dependency-check` | 依赖管理检查 | ~1 分钟 |

### 触发条件

```yaml
on:
  push:
    branches: [main, master, develop]
    paths-ignore:
      - "**.md"
      - "docs/**"
  pull_request:
    branches: [main, master, develop]
```

- **Push**: 推送到 main/master/develop 分支时触发
- **Pull Request**: 向上述分支发起 PR 时触发
- **Paths Ignore**: 仅修改 markdown 或 docs 目录时不触发

## 缓存策略

### 1. Pip 依赖缓存

```yaml
- uses: actions/cache@v4
  with:
    path: ~/.cache/pip
    key: ${{ runner.os }}-pip-${{ hashFiles('**/requirements*.txt', '**/pyproject.toml', '**/setup.py') }}
    restore-keys: |
      ${{ runner.os }}-pip-
```

**策略说明：**
- **缓存键**: 基于 requirements.txt、pyproject.toml、setup.py 的哈希值
- **恢复键**: 使用前缀匹配，允许部分缓存命中
- **作用**: 避免每次重复下载 PyTorch、Transformers 等大型包

### 2. HuggingFace 模型缓存

```yaml
- uses: actions/cache@v4
  with:
    path: ~/.cache/huggingface
    key: ${{ runner.os }}-huggingface-${{ hashFiles('**/smoke_test.py') }}
    restore-keys: |
      ${{ runner.os }}-huggingface-
```

**策略说明：**
- **缓存路径**: `~/.cache/huggingface` 存储下载的模型文件
- **缓存键**: 基于 smoke_test.py 的哈希（模型版本变更时更新）
- **模型**: `google/flan-t5-small` (~300MB)

### 3. 缓存失效场景

| 场景 | 行为 |
|------|------|
| 依赖文件变更 | 生成新缓存键，重新下载依赖 |
| 模型文件变更 | smoke_test.py 更新触发模型缓存刷新 |
| 缓存过期 | GitHub 7 天无访问自动清理 |
| 手动清除 | 通过 Actions 界面可手动删除缓存 |

## 超时策略

每个任务都设置了合理的超时时间：

```yaml
timeout-minutes: 10  # 或 15、5，根据任务复杂度
```

| 任务 | 超时 | 理由 |
|------|------|------|
| lint-and-typecheck | 10 分钟 | 安装 lint 工具较快 |
| import-check | 10 分钟 | 需要安装 PyTorch CPU 版 |
| smoke-test | 15 分钟 | 需要下载模型并运行推理 |
| structure-check | 5 分钟 | 纯文件检查 |
| dependency-check | 10 分钟 | 可能有网络请求 |

### 步骤级超时

Smoke test 中的模型推理步骤设置了额外超时：

```yaml
- name: Run smoke tests
  timeout-minutes: 10
  run: python tests/smoke_test.py
```

**超时后的行为：**
- 任务被强制终止
- 标记为失败
- 不会触发后续依赖任务

## 失败策略

### 1. 任务依赖关系

```
lint-and-typecheck ──┐
import-check ────────┼──> smoke-test ───> (完成)
structure-check ─────┘
```

- **并行执行**: lint、import-check、structure-check 同时运行
- **条件执行**: smoke-test 依赖 import-check 成功
- **独立执行**: dependency-check 始终独立运行

### 2. 失败容忍策略

#### Lint 任务（非阻塞）

```yaml
- name: Run Ruff linter
  run: ruff check . --output-format=github || true
```

使用 `|| true` 确保 lint 问题不会阻塞 CI：
- 适合遗留代码逐步改进
- 严重问题仍需在 PR 中修复
- 可在 PR 检查中查看警告

#### 关键任务（阻塞）

- `import-check`: 导入失败直接终止 CI
- `smoke-test`: 测试失败直接终止 CI
- `structure-check`: 文件缺失直接终止 CI

### 3. 并发控制

```yaml
concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true
```

- **同一分支**: 新提交自动取消正在运行的旧工作流
- **节省资源**: 避免冗余运行
- **快速反馈**: 始终基于最新代码检查结果

## Smoke Test 说明

### 测试范围

[tests/smoke_test.py](tests/smoke_test.py) 包含以下测试类：

#### 1. TestImports - 导入测试
验证所有模块可正常导入，不执行实际代码：
- `dataset.py`: SAMSumDataset, get_tokenizer
- `infer.py`: SummaryGenerator
- `api.py`: app, service, GeneratorService
- `train.py`: main
- `eval.py`: main

#### 2. TestSummaryGenerator - 推理模块测试
使用 `google/flan-t5-small` 基础模型测试：
- 生成器初始化
- 生成配置获取
- 模型信息获取
- 摘要统计计算
- 文本预处理
- 单条/批量生成（轻量级）

#### 3. TestAPI - FastAPI 测试
使用 `fastapi.testclient.TestClient`：
- 根端点 HTML 返回
- 健康检查端点
- 输入参数验证（422 错误）
- API 文档端点

#### 4. TestRequestModels - 请求模型测试
验证 Pydantic 模型：
- SummaryRequest 验证
- BatchSummaryRequest 验证

#### 5. TestDataset - 数据集测试
- Tokenizer 加载
- 数据集初始化（网络失败时跳过）

### 为什么使用基础模型？

```python
model_name = "google/flan-t5-small"  # 基础模型，非训练后模型
```

1. **无需训练**: CI 不跑训练，节省时间和计算资源
2. **快速下载**: 基础模型可从 HuggingFace Hub 快速获取
3. **验证结构**: 确保代码逻辑正确，不验证模型质量
4. **可复现**: 基础模型版本固定，测试结果稳定

### 轻量级设计

```python
# 使用最小配置加速测试
generator = SummaryGenerator(
    model_path=self.model_name,
    device="cpu",
    max_target_length=16,  # 短输出
    num_beams=1  # 贪婪解码，非 beam search
)
```

## 本地运行测试

### 使用 Conda 环境（推荐）

根据你的要求，使用现有的 `yolov11` 环境：

```bash
# 激活环境
conda activate yolov11

# 安装额外依赖（如果尚未安装）
pip install fastapi uvicorn pydantic httpx rouge-score

# 运行 smoke tests
python tests/smoke_test.py
```

### 使用虚拟环境

```bash
# 创建虚拟环境
python -m venv venv

# 激活（Windows）
venv\Scripts\activate

# 激活（Linux/Mac）
source venv/bin/activate

# 安装依赖
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers datasets fastapi uvicorn pydantic tqdm numpy httpx rouge-score

# 运行测试
python tests/smoke_test.py
```

### 运行单个测试类

```bash
# 仅运行 API 测试
python -m unittest tests.smoke_test.TestAPI -v

# 仅运行推理测试
python -m unittest tests.smoke_test.TestSummaryGenerator -v

# 仅运行导入测试
python -m unittest tests.smoke_test.TestImports -v
```

## 故障排查

### 常见问题

#### 1. 模型下载超时

**现象**: Smoke test 在模型下载时超时

**解决**:
```yaml
# 增加超时时间
timeout-minutes: 20

# 或使用已缓存的模型
- uses: actions/cache@v4
  with:
    path: ~/.cache/huggingface
    key: ${{ runner.os }}-huggingface-v1  # 固定版本
```

#### 2. 内存不足

**现象**: `RuntimeError: CUDA out of memory` 或进程被杀死

**解决**:
```python
# 确保使用 CPU
device="cpu"

# 减小模型尺寸
max_source_length=128
max_target_length=16
```

#### 3. 导入失败

**现象**: `ModuleNotFoundError` 或 `ImportError`

**排查**:
```bash
# 检查依赖是否安装
pip list | grep transformers
pip list | grep torch

# 检查 Python 路径
python -c "import sys; print(sys.path)"

# 检查文件是否存在
ls -la dataset.py infer.py api.py
```

#### 4. Lint 检查失败

**现象**: Ruff 或 MyPy 报告大量错误

**解决**:
```bash
# 自动修复部分问题
ruff check . --fix

# 格式化代码
ruff format .

# 或暂时在 CI 中跳过
run: ruff check . || true
```

### 调试 CI

#### 启用调试日志

```yaml
- name: Debug
  run: |
    python -c "import sys; print(sys.executable)"
    python -c "import torch; print(torch.__version__)"
    pip list
```

#### 重运行失败任务

在 GitHub Actions 界面：
1. 进入失败的 Workflow
2. 点击右上角 "Re-run jobs"
3. 选择 "Re-run failed jobs" 或 "Re-run all jobs"

#### 本地模拟 CI 环境

使用 [act](https://github.com/nektos/act) 工具：

```bash
# 安装 act
brew install act  # macOS

# 运行 CI 工作流
act -j smoke-test
```

## 扩展建议

### 添加更多测试

```python
# tests/test_integration.py
class TestIntegration(unittest.TestCase):
    def test_end_to_end(self):
        """测试完整流程"""
        # 加载数据 -> 训练（mock）-> 推理 -> API 服务
        pass
```

### 添加性能测试

```yaml
# ci.yml 新增任务
performance-test:
  name: Performance Test
  runs-on: ubuntu-latest
  steps:
    - uses: actions/checkout@v4
    - name: Benchmark inference speed
      run: python tests/benchmark.py
```

### 添加安全扫描

```yaml
security-scan:
  name: Security Scan
  runs-on: ubuntu-latest
  steps:
    - uses: actions/checkout@v4
    - name: Run Bandit
      run: |
        pip install bandit
        bandit -r . -f json -o bandit-report.json || true
```

## 参考资源

- [GitHub Actions 文档](https://docs.github.com/en/actions)
- [FastAPI Testing](https://fastapi.tiangolo.com/tutorial/testing/)
- [HuggingFace Cache 管理](https://huggingface.co/docs/transformers/installation#cache-setup)
- [Ruff 配置指南](https://docs.astral.sh/ruff/configuration/)
