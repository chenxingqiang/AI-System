# Lab 11: LLM 高效微调

本实验将学习使用 LoRA 和 QLoRA 技术对大语言模型进行高效微调。

## 实验目标

1. 理解 LoRA（Low-Rank Adaptation）的原理
2. 使用 PEFT 库实现 LoRA 微调
3. 使用 QLoRA 实现量化微调
4. 将微调后的模型合并并部署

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
uv pip install torch transformers peft datasets accelerate bitsandbytes trl
```

## 实验内容

### 实验 11.1: LoRA 基础

运行 `lora_basic.py` 了解 LoRA 的基本用法：

```bash
python lora_basic.py
```

### 实验 11.2: 指令微调

使用 Alpaca 格式数据对模型进行指令微调：

```bash
python lora_instruction_tuning.py \
    --model_name Qwen/Qwen2-1.5B-Instruct \
    --output_dir ./lora_output \
    --num_epochs 1
```

### 实验 11.3: QLoRA 量化微调

使用 4-bit 量化进行更高效的微调：

```bash
python qlora_finetuning.py \
    --model_name Qwen/Qwen2-1.5B-Instruct \
    --output_dir ./qlora_output
```

### 实验 11.4: 模型合并与推理

将 LoRA 权重合并到基础模型：

```bash
python merge_and_inference.py \
    --base_model Qwen/Qwen2-1.5B-Instruct \
    --lora_path ./lora_output \
    --output_path ./merged_model
```

## LoRA 原理

LoRA 的核心思想是冻结预训练模型权重，只训练低秩分解矩阵：

```
W_new = W + ΔW = W + BA

其中:
- W: 原始权重矩阵 [d × k]
- B: 低秩矩阵 [d × r]
- A: 低秩矩阵 [r × k]
- r << min(d, k): 秩，通常 4-64
```

## 实验报告

完成实验后，请回答以下问题：

1. LoRA 相比全参数微调有什么优势？
2. 如何选择合适的 LoRA rank？
3. QLoRA 如何在量化模型上进行微调？
4. 微调后模型的效果如何？

## 参考资料

- [LoRA 论文](https://arxiv.org/abs/2106.09685)
- [QLoRA 论文](https://arxiv.org/abs/2305.14314)
- [PEFT 文档](https://huggingface.co/docs/peft)
- [课程教材第 14 章](../../Textbook/第14章-大语言模型系统/14-前言.md)
