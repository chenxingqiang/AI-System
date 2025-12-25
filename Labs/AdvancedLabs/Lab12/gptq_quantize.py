# MIT License
# Copyright (c) Microsoft Corporation.

"""
Lab 12.1: GPTQ 量化

本脚本演示如何使用 AutoGPTQ 对 LLM 进行量化。
"""

import argparse
import torch
from transformers import AutoTokenizer
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig


def generate_calibration_data(tokenizer, num_samples=128, seq_len=512):
    """生成校准数据"""
    # 简单的校准文本（实际应用中应使用更多样化的数据）
    calibration_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subset of artificial intelligence.",
        "Deep learning models can learn complex patterns from data.",
        "Natural language processing enables computers to understand human language.",
        "Transformer architecture has revolutionized NLP tasks.",
    ] * (num_samples // 5 + 1)
    
    calibration_data = []
    for text in calibration_texts[:num_samples]:
        tokenized = tokenizer(
            text,
            return_tensors="pt",
            max_length=seq_len,
            padding="max_length",
            truncation=True,
        )
        calibration_data.append(tokenized.input_ids)
    
    return calibration_data


def main():
    parser = argparse.ArgumentParser(description="GPTQ 量化")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-1.5B-Instruct")
    parser.add_argument("--output_dir", type=str, default="./qwen2-1.5b-gptq-4bit")
    parser.add_argument("--bits", type=int, default=4, choices=[2, 3, 4, 8])
    parser.add_argument("--group_size", type=int, default=128)
    parser.add_argument("--num_samples", type=int, default=128)
    args = parser.parse_args()

    print("=" * 60)
    print("Lab 12.1: GPTQ 量化")
    print("=" * 60)

    # 1. 配置量化参数
    print("\n[1/5] 配置量化参数...")
    quantize_config = BaseQuantizeConfig(
        bits=args.bits,                    # 量化位数
        group_size=args.group_size,        # 分组大小
        desc_act=True,                     # 激活值降序处理
        model_file_base_name="model",      # 模型文件名
    )
    print(f"量化配置:")
    print(f"  - 位数: {args.bits}-bit")
    print(f"  - 分组大小: {args.group_size}")
    print(f"  - 降序激活: True")

    # 2. 加载模型
    print("\n[2/5] 加载模型...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )
    
    model = AutoGPTQForCausalLM.from_pretrained(
        args.model_name,
        quantize_config=quantize_config,
        trust_remote_code=True,
    )
    
    # 计算原始模型大小
    param_count = sum(p.numel() for p in model.parameters())
    original_size_gb = param_count * 2 / 1024**3  # FP16
    print(f"原始模型参数量: {param_count:,}")
    print(f"原始模型大小 (FP16): {original_size_gb:.2f} GB")

    # 3. 准备校准数据
    print(f"\n[3/5] 准备校准数据 ({args.num_samples} 样本)...")
    calibration_data = generate_calibration_data(
        tokenizer,
        num_samples=args.num_samples,
    )

    # 4. 执行量化
    print("\n[4/5] 执行 GPTQ 量化...")
    print("这可能需要几分钟...")
    model.quantize(calibration_data)

    # 5. 保存量化模型
    print(f"\n[5/5] 保存量化模型到 {args.output_dir}...")
    model.save_quantized(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # 计算量化后大小
    quantized_size_gb = param_count * args.bits / 8 / 1024**3
    compression_ratio = original_size_gb / quantized_size_gb
    
    print(f"\n" + "=" * 60)
    print("量化完成！")
    print("=" * 60)
    print(f"量化后模型大小: ~{quantized_size_gb:.2f} GB")
    print(f"压缩比: {compression_ratio:.1f}x")

    # 测试量化模型
    print("\n测试量化模型推理:")
    print("-" * 40)
    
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


if __name__ == "__main__":
    main()
