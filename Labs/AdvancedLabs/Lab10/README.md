# Lab 10: LLM 推理系统

本实验将学习使用 vLLM 和 SGLang 部署和优化大语言模型推理服务。

## 实验目标

1. 理解 LLM 推理的核心概念（KV Cache、Continuous Batching）
2. 使用 vLLM 部署高吞吐量推理服务
3. 使用 SGLang 实现结构化输出和前缀缓存
4. 比较不同推理引擎的性能

## 环境要求

- GPU: NVIDIA GPU，显存 >= 16GB（推荐 24GB+）
- CUDA: 12.4+
- Python: 3.11+

## 环境安装

```bash
# 创建虚拟环境
uv venv --python 3.11
source .venv/bin/activate

# 安装依赖
uv pip install vllm "sglang[all]" transformers openai httpx
```

## 实验内容

### 实验 10.1: vLLM 基础使用

运行 `vllm_basic.py` 学习 vLLM 的基本用法：

```bash
python vllm_basic.py
```

### 实验 10.2: vLLM OpenAI 兼容服务

启动 vLLM 服务器并使用 OpenAI 客户端调用：

```bash
# 终端 1: 启动服务器
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-1.5B-Instruct \
    --port 8000

# 终端 2: 运行客户端
python vllm_client.py
```

### 实验 10.3: SGLang 结构化生成

运行 `sglang_structured.py` 学习 SGLang 的结构化输出：

```bash
python sglang_structured.py
```

### 实验 10.4: 性能对比

运行 `benchmark.py` 比较不同配置的吞吐量：

```bash
python benchmark.py
```

## 实验报告

完成实验后，请回答以下问题：

1. vLLM 的 PagedAttention 如何提高内存利用率？
2. SGLang 的 RadixAttention 与 vLLM 的 Prefix Caching 有何区别？
3. Continuous Batching 相比静态批处理有什么优势？
4. 在你的硬件上，两种引擎的吞吐量分别是多少？

## 参考资料

- [vLLM 文档](https://docs.vllm.ai/)
- [SGLang 文档](https://sgl-project.github.io/)
- [课程教材第 14 章](../../Textbook/第14章-大语言模型系统/14-前言.md)
