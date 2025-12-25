# MIT License
# Copyright (c) Microsoft Corporation.

"""
Lab 11.3: QLoRA 量化微调

本脚本演示如何使用 QLoRA 在 4-bit 量化模型上进行微调。
"""

import argparse
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer


# 示例训练数据
SAMPLE_DATA = [
    {"text": "### Human: What is AI?\n### Assistant: AI stands for Artificial Intelligence."},
    {"text": "### Human: Explain deep learning.\n### Assistant: Deep learning is a subset of machine learning."},
    {"text": "### Human: What is Python?\n### Assistant: Python is a programming language."},
]


def main():
    parser = argparse.ArgumentParser(description="QLoRA 量化微调")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-1.5B-Instruct")
    parser.add_argument("--output_dir", type=str, default="./qlora_output")
    parser.add_argument("--num_epochs", type=int, default=1)
    args = parser.parse_args()

    print("=" * 60)
    print("Lab 11.3: QLoRA 量化微调")
    print("=" * 60)

    # 1. 配置 4-bit 量化
    print("\n[1/6] 配置 4-bit 量化...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,                     # 使用 4-bit 量化
        bnb_4bit_quant_type="nf4",             # NormalFloat4 量化类型
        bnb_4bit_compute_dtype=torch.float16,  # 计算使用 FP16
        bnb_4bit_use_double_quant=True,        # 双重量化
    )
    print("量化配置:")
    print("  - 量化位数: 4-bit")
    print("  - 量化类型: NF4")
    print("  - 计算精度: FP16")
    print("  - 双重量化: 启用")

    # 2. 加载量化模型
    print("\n[2/6] 加载 4-bit 量化模型...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 显示内存使用
    if torch.cuda.is_available():
        memory_used = torch.cuda.memory_allocated() / 1024**3
        print(f"GPU 内存使用: {memory_used:.2f} GB")

    # 3. 准备模型进行 k-bit 训练
    print("\n[3/6] 准备模型进行量化训练...")
    model = prepare_model_for_kbit_training(model)

    # 4. 配置 LoRA
    print("\n[4/6] 配置 LoRA...")
    lora_config = LoraConfig(
        r=16,                                   # QLoRA 通常使用更大的 rank
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5. 准备数据集
    print("\n[5/6] 准备数据集...")
    dataset = Dataset.from_list(SAMPLE_DATA)

    # 6. 训练配置
    print("\n[6/6] 开始 QLoRA 训练...")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=1,
        save_strategy="epoch",
        fp16=True,
        optim="paged_adamw_8bit",  # 使用分页优化器减少内存
        warmup_ratio=0.1,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=256,
    )
    
    trainer.train()

    # 保存
    print(f"\n保存模型到 {args.output_dir}...")
    trainer.save_model(args.output_dir)

    # 显示最终内存使用
    if torch.cuda.is_available():
        memory_used = torch.cuda.memory_allocated() / 1024**3
        memory_reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"\n最终 GPU 内存:")
        print(f"  - 已分配: {memory_used:.2f} GB")
        print(f"  - 已预留: {memory_reserved:.2f} GB")

    print("\n" + "=" * 60)
    print("QLoRA 训练完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
