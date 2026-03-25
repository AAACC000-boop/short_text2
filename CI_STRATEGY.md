# CI/CD 策略说明

## 概述

本文档详细说明了 GitHub Actions CI 流水线的设计策略，包括缓存策略、超时策略、失败策略等核心配置。

## 流水线结构

```
┌─────────────────────────────────────────────────────────────┐
│                    CI Pipeline                              │
├─────────────────────────────────────────────────────────────┤
│  Trigger: push / pull_request                               │
│  Paths-ignore: *.md, docs/                                  │
├─────────────────────────────────────────────────────────────┤
│  Concurrency: 1 job per branch (cancel-in-progress: true)   │
└─────────────────────────────────────────────────────────────┘
           │                              │
           ▼                              ▼
┌──────────────────┐         ┌──────────────────────────┐
│  Code Quality    │────────▶│  Inference Module Test   │
│  (flake8, black, │         └──────────────────────────┘
│   isort, mypy)   │         ┌──────────────────────────┐
└──────────────────┘────────▶│  API Service Test        │
           │                 └──────────────────────────┘
           │                 ┌──────────────────────────┐
           └────────────────▶│  Dataset Loading Test    │
           │                 └──────────────────────────┘
           │                 ┌──────────────────────────┐
           └────────────────▶│  Compatibility Test      │
                              (Python 3.8, 3.9, 3.10, 3.11)
                             └──────────────────────────┘
```

## 缓存策略 (Caching Strategy)

### 1. Pip 依赖缓存

**配置**:
```yaml
- uses: actions/setup-python@v5
  with:
    python-version: '3.10'
    cache: 'pip'
```

**策略说明**:
- **缓存键**: 基于 `requirements.txt` 和 `setup.py` 的哈希值
- **缓存路径**: `~/.cache/pip` (Linux/macOS), `~\AppData\Local\pip\Cache` (Windows)
- **恢复策略**: 先尝试精确匹配，否则尝试前缀匹配
- **过期时间**: 7 天未使用自动清理

**优势**:
- ✅ 减少依赖安装时间（从 ~2 分钟降至 ~10 秒）
- ✅ 跨作业共享依赖缓存
- ✅ 自动处理依赖版本变更

### 2. Hugging Face 模型缓存

**配置**:
```yaml
- uses: actions/cache@v4
  with:
    path: ~/.cache/huggingface
    key: ${{ runner.os }}-huggingface-${{ hashFiles('**/requirements.txt') }}
    restore-keys: |
      ${{ runner.os }}-huggingface-
```

**策略说明**:
- **缓存内容**: 预训练模型 (`google/flan-t5-small`, ~300MB)
- **缓存键**: 操作系统 + requirements.txt 哈希
- **回退策略**: 找不到精确匹配时恢复任何可用的 huggingface 缓存

**优势**:
- ✅ 减少模型下载时间（首次 ~1 分钟，后续 ~5 秒）
- ✅ 避免重复下载相同模型
- ✅ 支持跨测试作业共享模型

### 3. 数据集缓存

**配置**:
```yaml
- uses: actions/cache@v4
  with:
    path: ~/.cache/huggingface/datasets
    key: ${{ runner.os }}-datasets-${{ hashFiles('**/dataset.py') }}
    restore-keys: |
      ${{ runner.os }}-datasets-
```

**策略说明**:
- **缓存内容**: SAMSum 数据集 (~10MB)
- **缓存键**: 操作系统 + dataset.py 文件哈希
- **触发更新**: dataset.py 文件变更时重新缓存

**缓存决策矩阵**:

| 缓存类型 | 空间占用 | 节省时间 | 命中率 | 推荐策略 |
|----------|----------|----------|--------|----------|
| Pip依赖 | ~500MB | ~1-2分钟 | ~90% | ✅ 强制启用 |
| Hugging Face模型 | ~300MB | ~30-60秒 | ~85% | ✅ 强制启用 |
| 数据集 | ~10MB | ~5-10秒 | ~95% | ✅ 强制启用 |
| 训练检查点 | ~1GB+ | 不确定 | 低 | ❌ 不推荐 |

## 超时策略 (Timeout Strategy)

### 作业级别超时配置

| 作业名称 | 超时设置 | 预期耗时 | 说明 |
|---------|---------|----------|------|
| Code Quality Checks | 15 分钟 | 2-5 分钟 | 代码静态检查，无外部依赖 |
| Inference Module Test | 20 分钟 | 5-15 分钟 | 模型加载 + 推理测试 |
| API Service Test | 20 分钟 | 5-15 分钟 | API 端点测试 |
| Dataset Loading Test | 15 分钟 | 3-10 分钟 | 数据集下载验证 |
| Compatibility Test | 15 分钟 | 3-8 分钟 | 多 Python 版本兼容性 |

### 超时策略设计原则

1. **双重保护机制**:
   - Job 级别的 `timeout-minutes`（硬限制）
   - 测试框架级别的超时（如 pytest --timeout）

2. **超时设置公式**:
   ```
   超时时间 = 平均耗时 × 安全系数(2.5) + 固定缓冲(5分钟)
   ```
   
   示例：平均耗时 4 分钟 → 超时设置为 `4 × 2.5 + 5 = 15` 分钟

3. **首次运行例外**:
   - 无缓存时，允许较长的下载时间
   - 通过 restore-keys 策略尽量利用历史缓存

4. **测试级别的超时控制**:

```yaml
# 在 pytest 中使用超时控制
pytest tests/ -v --timeout=60  # 单个测试用例超时60秒
```

```python
# 代码级超时（可选）
import signal

def timeout_handler(signum, frame):
    raise TimeoutError("Test execution timed out")

signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(300)  # 5分钟超时
```

## 失败策略 (Failure Strategy)

### 1. 快速失败 (Fast Fail)

**配置**:
```yaml
strategy:
  fail-fast: false  # 兼容性测试设置为 false
  matrix:
    python-version: ['3.8', '3.9', '3.10', '3.11']
```

**策略说明**:

| 场景 | fail-fast 设置 | 原因 |
|------|---------------|------|
| 代码质量检查 | N/A | 单一作业，不适用 |
| 功能测试（必须通过） | N/A | 核心功能必须100%通过 |
| 兼容性矩阵测试 | false | 收集所有版本的结果再决策 |
| 部署流水线 | true | 任何环节失败立即停止 |

### 2. 依赖关系 (Needs)

**配置**:
```yaml
inference-test:
  needs: code-quality
  
api-test:
  needs: code-quality
  
dataset-test:
  needs: code-quality
  
compatibility-test:
  needs: code-quality
```

**DAG 结构**:
```
code-quality
    ├── inference-test
    ├── api-test
    ├── dataset-test
    └── compatibility-test
```

**策略说明**:
- ✅ 代码质量不通过则不运行功能测试
- ✅ 节省 CI 资源和时间
- ✅ 并行运行多个测试作业以节省时间
- ✅ 兼容性测试不阻塞其他测试

### 3. 部分失败处理

**continue-on-error 配置**:

```yaml
- name: Run mypy (type checking)
  run: |
    mypy --ignore-missing-imports --disallow-untyped-defs .
  continue-on-error: true  # 类型检查失败不阻止流水线继续
```

**错误严重性分级**:

| 检查项 | 严重性 | 失败处理 | 说明 |
|--------|--------|----------|------|
| flake8 E9/F63/F7/F82 | Critical | 停止流水线 | 语法错误、未定义变量等 |
| flake8 其他 | Warning | 继续，显示警告 | 代码风格问题 |
| black 格式检查 | High | 停止流水线 | 代码格式不统一 |
| isort 导入检查 | High | 停止流水线 | 导入顺序不统一 |
| mypy 类型检查 | Medium | 继续，标记警告 | 类型注解问题 |

### 4. 失败通知机制

```yaml
- name: Notify on failure
  if: failure()
  run: |
    echo "CI Pipeline failed at $(date)"
    echo "Job: ${{ github.job }}"
    echo "Commit: ${{ github.sha }}"
    # 可集成 Slack/邮件通知
```

## 并发策略 (Concurrency Strategy)

### 配置

```yaml
concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true
```

### 策略说明

| 场景 | 行为 |
|------|------|
| 新的 push 触发 | 取消正在运行的同一分支的旧 CI 作业 |
| 同一 PR 更新 | 只运行最新 commit 的 CI |
| 不同分支 | 并行运行，互不干扰 |

**优势**:
- ✅ 节省 CI 资源
- ✅ 只验证最新代码
- ✅ 减少等待时间
- ✅ 避免旧作业干扰

## 触发策略 (Trigger Strategy)

### 配置

```yaml
on:
  push:
    branches: [ main, master ]
    paths-ignore:
      - '**.md'
      - 'docs/**'
  pull_request:
    branches: [ main, master ]
    paths-ignore:
      - '**.md'
      - 'docs/**'
```

### 路径过滤策略

| 文件模式 | 是否触发 CI | 说明 |
|----------|------------|------|
| `*.py` | ✅ 是 | Python 源码变更 |
| `requirements.txt` | ✅ 是 | 依赖变更 |
| `.github/workflows/*.yml` | ✅ 是 | CI 配置变更 |
| `**.md` | ❌ 否 | 文档变更 |
| `docs/**` | ❌ 否 | 文档目录 |
| `.gitignore` | ❌ 否 | Git 配置 |

## 资源优化策略

### 1. 作业并行化

```
原串行执行: [代码质量] → [推理测试] → [API测试] → [数据集测试] → [兼容性测试] = ~45分钟

优化后并行: 
        [代码质量]
            │
            ├─────────┬─────────┬─────────┐
            ▼         ▼         ▼         ▼
    [推理测试] [API测试] [数据集测试] [兼容性测试]
    
    总耗时 = max(各作业耗时) ≈ ~20分钟
```

### 2. 按需运行测试

通过 GitHub Actions 标签控制：

```yaml
jobs:
  full-test:
    if: contains(github.event.pull_request.labels.*.name, 'run-full-test')
    runs-on: ubuntu-latest
    # ... 完整测试套件 ...
  
  quick-test:
    if: "!contains(github.event.pull_request.labels.*.name, 'run-full-test')"
    runs-on: ubuntu-latest
    # ... 快速测试 ...
```

### 3. 缓存命中率优化

```yaml
# 分层缓存键设计
key: |
  ${{ runner.os }}-huggingface-
  ${{ hashFiles('**/requirements.txt') }}-
  ${{ github.sha }}

restore-keys: |
  ${{ runner.os }}-huggingface-${{ hashFiles('**/requirements.txt') }}-
  ${{ runner.os }}-huggingface-
```

## 安全考量

1. **Secrets 管理**:
   - 不在日志中输出敏感信息
   - 使用 GitHub Secrets 管理凭证
   - 限制 secrets 可见范围

2. **外部依赖安全**:
   - 使用固定版本的依赖包
   - 避免从不可信源下载
   - 定期扫描依赖漏洞

3. **执行环境隔离**:
   - 使用 GitHub 托管的 runner（安全）
   - 避免在 CI 中运行特权容器
   - 限制作业权限

## 监控与改进

### 关键指标追踪

| 指标 | 计算公式 | 目标值 |
|------|----------|--------|
| 流水线总耗时 | 从触发到完成 | < 20 分钟 |
| 缓存命中率 | 命中次数 / 总运行次数 | > 80% |
| 成功率 | 成功次数 / 总运行次数 | > 95% |
| 平均恢复时间 | 从失败到恢复的时间 | < 1 小时 |

### 持续改进循环

```
┌─────────────────────────────────────────────────────────┐
│  1. 监控 CI 运行数据                                    │
│     - 耗时、成功率、缓存命中率                           │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│  2. 识别瓶颈                                           │
│     - 哪些步骤最慢？                                    │
│     - 哪些作业经常失败？                                │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│  3. 优化调整                                           │
│     - 调整超时设置                                     │
│     - 改进缓存策略                                     │
│     - 优化测试用例                                     │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│  4. 验证效果                                           │
│     - 指标是否改善？                                    │
│     - 开发者体验是否提升？                              │
└─────────────────────────────────────────────────────────┘
```