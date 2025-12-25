# MIT License
# Copyright (c) Microsoft Corporation.

"""
Lab 11.4: LoRA 模型合并与推理

本脚本演示如何将 LoRA 权重合并到基础模型并进行推理。
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def merge_lora_weights(base_model_path: str, lora_path: str, output_path: str):
    """合并 LoRA 权重到基础模型"""
    print("\n[1/3] 加载基础模型...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        trust_remote_code=True,
    )

    print("\n[2/3] 加载 LoRA 权重...")
    model = PeftModel.from_pretrained(base_model, lora_path)
    
    print("\n[3/3] 合并权重...")
    merged_model = model.merge_and_unload()
    
    print(f"\n保存合并后的模型到 {output_path}...")
    merged_model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    
    return merged_model, tokenizer


def run_inference(model, tokenizer, prompts: list):
    """运行推理"""
    print("\n" + "=" * 60)
    print("推理测试")
    print("=" * 60)
    
    for i, prompt in enumerate(prompts):
        print(f"\n[Prompt {i+1}]: {prompt}")
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # 提取生成的部分
        generated = response[len(prompt):].strip()
        print(f"[Response]: {generated}")
        print("-" * 40)


def compare_models(base_model_path: str, lora_path: str, prompt: str):
    """比较基础模型和 LoRA 微调后模型的输出"""
    print("\n" + "=" * 60)
    print("模型对比")
    print("=" * 60)
    
    # 加载基础模型
    print("\n加载基础模型...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        trust_remote_code=True,
    )
    
    # 基础模型推理
    inputs = tokenizer(prompt, return_tensors="pt").to(base_model.device)
    with torch.no_grad():
        outputs = base_model.generate(**inputs, max_new_tokens=100)
    base_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # 加载 LoRA 模型
    print("加载 LoRA 微调模型...")
    lora_model = PeftModel.from_pretrained(base_model, lora_path)
    
    # LoRA 模型推理
    with torch.no_grad():
        outputs = lora_model.generate(**inputs, max_new_tokens=100)
    lora_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print(f"\nPrompt: {prompt}")
    print(f"\n[基础模型输出]:")
    print(base_response[len(prompt):].strip())
    print(f"\n[LoRA 微调后输出]:")
    print(lora_response[len(prompt):].strip())


def main():
    parser = argparse.ArgumentParser(description="LoRA 模型合并与推理")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2-1.5B-Instruct")
    parser.add_argument("--lora_path", type=str, default="./lora_output")
    parser.add_argument("--output_path", type=str, default="./merged_model")
    parser.add_argument("--merge", action="store_true", help="执行合并操作")
    parser.add_argument("--compare", action="store_true", help="对比模型输出")
    args = parser.parse_args()

    print("=" * 60)
    print("Lab 11.4: LoRA 模型合并与推理")
    print("=" * 60)

    if args.merge:
        # 合并模型
        model, tokenizer = merge_lora_weights(
            args.base_model,
            args.lora_path,
            args.output_path,
        )
        
        # 测试推理
        test_prompts = [
            "What is machine learning?",
            "Explain artificial intelligence.",
            "Write a short poem about technology.",
        ]
        run_inference(model, tokenizer, test_prompts)
        
    elif args.compare:
        # 对比模型
        compare_models(
            args.base_model,
            args.lora_path,
            "### Instruction:\nExplain what is deep learning.\n\n### Response:\n"
        )
    else:
        print("\n请指定操作:")
        print("  --merge: 合并 LoRA 权重到基础模型")
        print("  --compare: 对比基础模型和微调后模型")

    print("\n" + "=" * 60)
    print("完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
