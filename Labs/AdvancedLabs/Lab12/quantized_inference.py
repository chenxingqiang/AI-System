# MIT License
# Copyright (c) Microsoft Corporation.

"""
Lab 12.3: 量化模型推理

本脚本演示如何使用量化模型进行推理。
"""

import argparse
import time
import torch


def inference_with_vllm(model_path: str, quantization: str):
    """使用 vLLM 进行推理"""
    from vllm import LLM, SamplingParams
    
    print("\n使用 vLLM 进行推理...")
    
    llm = LLM(
        model=model_path,
        quantization=quantization,
        trust_remote_code=True,
        gpu_memory_utilization=0.8,
    )
    
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=100,
    )
    
    prompts = [
        "What is artificial intelligence?",
        "Explain deep learning in simple terms.",
        "What are the benefits of machine learning?",
    ]
    
    # 预热
    _ = llm.generate(prompts[:1], sampling_params)
    
    # 测试
    start_time = time.time()
    outputs = llm.generate(prompts, sampling_params)
    elapsed = time.time() - start_time
    
    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    
    print(f"\n推理结果:")
    print("-" * 40)
    for output in outputs:
        print(f"Q: {output.prompt}")
        print(f"A: {output.outputs[0].text.strip()}")
        print()
    
    print(f"性能统计:")
    print(f"  - 总时间: {elapsed:.2f}s")
    print(f"  - 生成 tokens: {total_tokens}")
    print(f"  - 吞吐量: {total_tokens/elapsed:.2f} tokens/s")


def inference_with_transformers(model_path: str, quantization: str):
    """使用 Transformers 进行推理"""
    from transformers import AutoTokenizer
    
    print("\n使用 Transformers 进行推理...")
    
    if quantization == "awq":
        from awq import AutoAWQForCausalLM
        model = AutoAWQForCausalLM.from_quantized(
            model_path,
            fuse_layers=True,
            trust_remote_code=True,
        )
    elif quantization == "gptq":
        from auto_gptq import AutoGPTQForCausalLM
        model = AutoGPTQForCausalLM.from_quantized(
            model_path,
            use_safetensors=True,
            trust_remote_code=True,
            device_map="auto",
        )
    else:
        raise ValueError(f"Unknown quantization: {quantization}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    prompts = [
        "What is artificial intelligence?",
        "Explain deep learning in simple terms.",
    ]
    
    print(f"\n推理结果:")
    print("-" * 40)
    
    total_tokens = 0
    start_time = time.time()
    
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                do_sample=True,
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        total_tokens += len(outputs[0])
        
        print(f"Q: {prompt}")
        print(f"A: {response[len(prompt):].strip()}")
        print()
    
    elapsed = time.time() - start_time
    
    print(f"性能统计:")
    print(f"  - 总时间: {elapsed:.2f}s")
    print(f"  - 生成 tokens: {total_tokens}")


def main():
    parser = argparse.ArgumentParser(description="量化模型推理")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--quantization", type=str, choices=["awq", "gptq"], required=True)
    parser.add_argument("--backend", type=str, choices=["vllm", "transformers"], default="transformers")
    args = parser.parse_args()

    print("=" * 60)
    print("Lab 12.3: 量化模型推理")
    print("=" * 60)
    print(f"模型路径: {args.model_path}")
    print(f"量化类型: {args.quantization}")
    print(f"推理后端: {args.backend}")

    if args.backend == "vllm":
        inference_with_vllm(args.model_path, args.quantization)
    else:
        inference_with_transformers(args.model_path, args.quantization)

    print("\n" + "=" * 60)
    print("完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
