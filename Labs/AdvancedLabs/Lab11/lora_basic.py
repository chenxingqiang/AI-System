# MIT License
# Copyright (c) Microsoft Corporation.

"""
Lab 11.1: LoRA 基础

本脚本演示 LoRA 的基本概念和用法。
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType


def count_parameters(model):
    """统计模型参数量"""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main():
    print("=" * 60)
    print("Lab 11.1: LoRA 基础")
    print("=" * 60)

    # 1. 加载基础模型
    print("\n[1/5] 加载基础模型...")
    model_name = "Qwen/Qwen2-1.5B-Instruct"
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    trainable_before, total_before = count_parameters(model)
    print(f"基础模型参数量: {total_before:,}")
    print(f"可训练参数量: {trainable_before:,}")

    # 2. 配置 LoRA
    print("\n[2/5] 配置 LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,                          # LoRA 秩
        lora_alpha=16,                # LoRA alpha（缩放因子）
        lora_dropout=0.05,            # Dropout 概率
        target_modules=["q_proj", "v_proj"],  # 应用 LoRA 的模块
        bias="none",                  # 不训练 bias
    )
    print(f"LoRA 配置:")
    print(f"  - rank (r): {lora_config.r}")
    print(f"  - alpha: {lora_config.lora_alpha}")
    print(f"  - target_modules: {lora_config.target_modules}")

    # 3. 应用 LoRA
    print("\n[3/5] 应用 LoRA...")
    model = get_peft_model(model, lora_config)
    
    trainable_after, total_after = count_parameters(model)
    print(f"LoRA 模型总参数量: {total_after:,}")
    print(f"可训练参数量: {trainable_after:,}")
    print(f"可训练参数占比: {trainable_after/total_after*100:.4f}%")

    # 4. 查看 LoRA 模块
    print("\n[4/5] LoRA 模块结构:")
    model.print_trainable_parameters()

    # 5. 测试推理
    print("\n[5/5] 测试推理...")
    test_prompt = "What is artificial intelligence?"
    
    inputs = tokenizer(test_prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.7,
            do_sample=True,
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Prompt: {test_prompt}")
    print(f"Response: {response}")

    # 6. 演示 LoRA 权重结构
    print("\n[Bonus] LoRA 权重结构:")
    print("-" * 40)
    for name, param in model.named_parameters():
        if "lora" in name.lower():
            print(f"{name}: {param.shape}")

    print("\n" + "=" * 60)
    print("实验完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
