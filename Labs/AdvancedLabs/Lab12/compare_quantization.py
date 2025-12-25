# MIT License
# Copyright (c) Microsoft Corporation.

"""
Lab 12.4: 量化方法对比

本脚本比较不同量化方法的效果和性能。
"""

import argparse
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import gc


def measure_memory():
    """测量 GPU 内存使用"""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated() / 1024**3
    return 0


def clear_memory():
    """清理 GPU 内存"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def benchmark_model(model, tokenizer, prompts, max_tokens=100):
    """测试模型性能"""
    total_tokens = 0
    
    # 预热
    inputs = tokenizer(prompts[0], return_tensors="pt").to(model.device)
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=10)
    
    # 正式测试
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start_time = time.time()
    
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
            )
        total_tokens += len(outputs[0]) - len(inputs.input_ids[0])
    
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    elapsed = time.time() - start_time
    
    return {
        "total_tokens": total_tokens,
        "time": elapsed,
        "tokens_per_second": total_tokens / elapsed,
    }


def test_fp16_model(model_name: str, prompts: list):
    """测试 FP16 模型"""
    print("\n" + "-" * 40)
    print("测试 FP16 模型")
    print("-" * 40)
    
    clear_memory()
    memory_before = measure_memory()
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    memory_after = measure_memory()
    model_memory = memory_after - memory_before
    
    results = benchmark_model(model, tokenizer, prompts)
    results["memory_gb"] = model_memory
    results["precision"] = "FP16"
    
    print(f"内存使用: {model_memory:.2f} GB")
    print(f"吞吐量: {results['tokens_per_second']:.2f} tokens/s")
    
    del model
    clear_memory()
    
    return results


def test_int8_model(model_name: str, prompts: list):
    """测试 INT8 量化模型"""
    print("\n" + "-" * 40)
    print("测试 INT8 量化模型 (bitsandbytes)")
    print("-" * 40)
    
    clear_memory()
    memory_before = measure_memory()
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=True,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    memory_after = measure_memory()
    model_memory = memory_after - memory_before
    
    results = benchmark_model(model, tokenizer, prompts)
    results["memory_gb"] = model_memory
    results["precision"] = "INT8"
    
    print(f"内存使用: {model_memory:.2f} GB")
    print(f"吞吐量: {results['tokens_per_second']:.2f} tokens/s")
    
    del model
    clear_memory()
    
    return results


def test_int4_model(model_name: str, prompts: list):
    """测试 INT4 量化模型"""
    print("\n" + "-" * 40)
    print("测试 INT4 量化模型 (bitsandbytes NF4)")
    print("-" * 40)
    
    from transformers import BitsAndBytesConfig
    
    clear_memory()
    memory_before = measure_memory()
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    memory_after = measure_memory()
    model_memory = memory_after - memory_before
    
    results = benchmark_model(model, tokenizer, prompts)
    results["memory_gb"] = model_memory
    results["precision"] = "INT4 (NF4)"
    
    print(f"内存使用: {model_memory:.2f} GB")
    print(f"吞吐量: {results['tokens_per_second']:.2f} tokens/s")
    
    del model
    clear_memory()
    
    return results


def main():
    parser = argparse.ArgumentParser(description="量化方法对比")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-1.5B-Instruct")
    args = parser.parse_args()

    print("=" * 60)
    print("Lab 12.4: 量化方法对比")
    print("=" * 60)
    print(f"测试模型: {args.model_name}")

    # 测试 prompts
    prompts = [
        "What is artificial intelligence?",
        "Explain machine learning.",
        "What is deep learning?",
    ]

    results = []

    # 测试不同精度
    try:
        results.append(test_fp16_model(args.model_name, prompts))
    except Exception as e:
        print(f"FP16 测试失败: {e}")

    try:
        results.append(test_int8_model(args.model_name, prompts))
    except Exception as e:
        print(f"INT8 测试失败: {e}")

    try:
        results.append(test_int4_model(args.model_name, prompts))
    except Exception as e:
        print(f"INT4 测试失败: {e}")

    # 汇总结果
    print("\n" + "=" * 60)
    print("对比结果汇总")
    print("=" * 60)
    print(f"{'精度':<15} {'内存 (GB)':<12} {'吞吐量 (tok/s)':<15}")
    print("-" * 45)
    for r in results:
        print(f"{r['precision']:<15} {r['memory_gb']:<12.2f} {r['tokens_per_second']:<15.2f}")

    if len(results) >= 2:
        baseline = results[0]
        print("\n相对于 FP16 基准:")
        for r in results[1:]:
            memory_ratio = baseline["memory_gb"] / r["memory_gb"]
            speed_ratio = r["tokens_per_second"] / baseline["tokens_per_second"]
            print(f"  {r['precision']}: 内存减少 {memory_ratio:.1f}x, 速度 {speed_ratio:.2f}x")

    print("\n" + "=" * 60)
    print("完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
