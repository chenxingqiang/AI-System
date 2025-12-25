# MIT License
# Copyright (c) Microsoft Corporation.

"""
Lab 12.2: AWQ 量化

本脚本演示如何使用 AutoAWQ 对 LLM 进行量化。
"""

import argparse
import torch
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="AWQ 量化")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-1.5B-Instruct")
    parser.add_argument("--output_dir", type=str, default="./qwen2-1.5b-awq-4bit")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=128)
    args = parser.parse_args()

    print("=" * 60)
    print("Lab 12.2: AWQ 量化")
    print("=" * 60)

    # 1. 量化配置
    print("\n[1/4] 配置量化参数...")
    quant_config = {
        "zero_point": True,            # 使用零点量化
        "q_group_size": args.group_size,  # 分组大小
        "w_bit": args.bits,            # 权重位数
        "version": "GEMM",             # 量化版本
    }
    print(f"量化配置:")
    print(f"  - 位数: {args.bits}-bit")
    print(f"  - 分组大小: {args.group_size}")
    print(f"  - 零点量化: True")

    # 2. 加载模型
    print("\n[2/4] 加载模型...")
    model = AutoAWQForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        safetensors=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )

    # 计算原始模型大小
    param_count = sum(p.numel() for p in model.parameters())
    original_size_gb = param_count * 2 / 1024**3  # FP16
    print(f"原始模型参数量: {param_count:,}")
    print(f"原始模型大小 (FP16): {original_size_gb:.2f} GB")

    # 3. 执行量化
    print("\n[3/4] 执行 AWQ 量化...")
    print("使用内置校准数据集...")
    model.quantize(
        tokenizer,
        quant_config=quant_config,
        calib_data="pileval",  # 使用内置校准数据
    )

    # 4. 保存量化模型
    print(f"\n[4/4] 保存量化模型到 {args.output_dir}...")
    model.save_quantized(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # 计算量化后大小
    quantized_size_gb = param_count * args.bits / 8 / 1024**3
    compression_ratio = original_size_gb / quantized_size_gb

    print(f"\n" + "=" * 60)
    print("AWQ 量化完成！")
    print("=" * 60)
    print(f"量化后模型大小: ~{quantized_size_gb:.2f} GB")
    print(f"压缩比: {compression_ratio:.1f}x")

    # 测试量化模型
    print("\n测试量化模型推理:")
    print("-" * 40)
    
    test_prompt = "Explain machine learning in simple terms:"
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
