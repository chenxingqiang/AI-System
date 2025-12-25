# Lab 12: LLM 量化部署

本实验将学习使用 GPTQ 和 AWQ 技术对大语言模型进行量化，以减少内存占用并加速推理。

## 实验目标

1. 理解 LLM 量化的基本原理
2. 使用 AutoGPTQ 进行 GPTQ 量化
3. 使用 AutoAWQ 进行 AWQ 量化
4. 比较不同量化方法的效果和性能

## 环境要求

- GPU: NVIDIA GPU，显存 >= 16GB
- CUDA: 12.4+
- Python: 3.11+

## 环境安装

```bash
# 创建虚拟环境
uv venv --python 3.11
source .venv/bin/activate

# 安装依赖
uv pip install torch transformers auto-gptq autoawq vllm
```

## 实验内容

### 实验 12.1: GPTQ 量化

运行 `gptq_quantize.py` 进行 GPTQ 量化：

```bash
python gptq_quantize.py \
    --model_name Qwen/Qwen2-1.5B-Instruct \
    --output_dir ./qwen2-1.5b-gptq-4bit
```

### 实验 12.2: AWQ 量化

运行 `awq_quantize.py` 进行 AWQ 量化：

```bash
python awq_quantize.py \
    --model_name Qwen/Qwen2-1.5B-Instruct \
    --output_dir ./qwen2-1.5b-awq-4bit
```

### 实验 12.3: 量化模型推理

使用量化模型进行推理测试：

```bash
python quantized_inference.py \
    --model_path ./qwen2-1.5b-awq-4bit \
    --quantization awq
```

### 实验 12.4: 性能对比

比较原始模型和量化模型的性能：

```bash
python compare_quantization.py
```

## 量化原理

### GPTQ (Generative Pre-trained Transformer Quantization)

GPTQ 使用逐层量化，最小化重构误差：
- 基于 Hessian 矩阵的逆进行误差补偿
- 逐列处理权重，补偿量化误差
- 支持 2/3/4/8 bit 量化

### AWQ (Activation-aware Weight Quantization)

AWQ 通过保护重要权重来提升量化质量：
- 根据激活值识别重要权重
- 使用等效变换保护重要权重
- 无需混合精度，推理效率高

## 实验报告

完成实验后，请回答以下问题：

1. GPTQ 和 AWQ 的核心区别是什么？
2. 量化对模型精度的影响如何？
3. 量化后推理速度提升了多少？
4. 如何选择合适的量化方法？

## 参考资料

- [GPTQ 论文](https://arxiv.org/abs/2210.17323)
- [AWQ 论文](https://arxiv.org/abs/2306.00978)
- [AutoGPTQ 文档](https://github.com/AutoGPTQ/AutoGPTQ)
- [AutoAWQ 文档](https://github.com/casper-hansen/AutoAWQ)
- [课程教材第 14 章](../../Textbook/第14章-大语言模型系统/14.5-LLM量化与压缩.md)
