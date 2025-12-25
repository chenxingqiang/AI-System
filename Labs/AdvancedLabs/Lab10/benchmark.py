# MIT License
# Copyright (c) Microsoft Corporation.

"""
Lab 10.4: LLM 推理性能测试

本脚本测试 vLLM 在不同配置下的吞吐量和延迟。
"""

import time
import argparse
from typing import List
import torch


def generate_prompts(num_prompts: int, prompt_len: int = 50) -> List[str]:
    """生成测试 prompt"""
    base_prompt = "This is a test prompt for benchmarking LLM inference performance. "
    prompts = []
    for i in range(num_prompts):
        prompt = f"[Test {i+1}] " + base_prompt * (prompt_len // len(base_prompt) + 1)
        prompts.append(prompt[:prompt_len])
    return prompts


def benchmark_vllm(
    model_name: str,
    num_prompts: int = 100,
    output_len: int = 100,
    tensor_parallel_size: int = 1,
):
    """测试 vLLM 吞吐量"""
    from vllm import LLM, SamplingParams
    
    print(f"\n{'='*60}")
    print(f"vLLM 性能测试")
    print(f"{'='*60}")
    print(f"模型: {model_name}")
    print(f"请求数: {num_prompts}")
    print(f"输出长度: {output_len}")
    print(f"张量并行: {tensor_parallel_size}")
    
    # 加载模型
    print("\n加载模型...")
    start_load = time.time()
    llm = LLM(
        model=model_name,
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
    )
    load_time = time.time() - start_load
    print(f"模型加载时间: {load_time:.2f}s")
    
    # 准备 prompts
    prompts = generate_prompts(num_prompts)
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=output_len,
    )
    
    # 预热
    print("\n预热中...")
    _ = llm.generate(prompts[:5], sampling_params)
    
    # 正式测试
    print("\n开始测试...")
    torch.cuda.synchronize()
    start_time = time.time()
    
    outputs = llm.generate(prompts, sampling_params)
    
    torch.cuda.synchronize()
    end_time = time.time()
    
    # 统计结果
    total_time = end_time - start_time
    total_output_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    
    throughput = total_output_tokens / total_time
    latency_per_request = total_time / num_prompts
    
    print(f"\n{'='*60}")
    print(f"测试结果")
    print(f"{'='*60}")
    print(f"总时间: {total_time:.2f}s")
    print(f"总输出 tokens: {total_output_tokens}")
    print(f"吞吐量: {throughput:.2f} tokens/s")
    print(f"平均延迟: {latency_per_request*1000:.2f} ms/request")
    print(f"{'='*60}")
    
    return {
        "throughput": throughput,
        "latency": latency_per_request,
        "total_time": total_time,
    }


def benchmark_batch_sizes(model_name: str):
    """测试不同 batch size 的影响"""
    from vllm import LLM, SamplingParams
    
    print(f"\n{'='*60}")
    print(f"Batch Size 影响测试")
    print(f"{'='*60}")
    
    llm = LLM(model=model_name, trust_remote_code=True)
    
    batch_sizes = [1, 4, 8, 16, 32]
    results = []
    
    for batch_size in batch_sizes:
        prompts = generate_prompts(batch_size)
        sampling_params = SamplingParams(max_tokens=100, temperature=0.7)
        
        # 预热
        _ = llm.generate(prompts[:1], sampling_params)
        
        # 测试
        torch.cuda.synchronize()
        start = time.time()
        outputs = llm.generate(prompts, sampling_params)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        
        total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        throughput = total_tokens / elapsed
        
        results.append({
            "batch_size": batch_size,
            "throughput": throughput,
            "time": elapsed,
        })
        print(f"Batch Size {batch_size:3d}: {throughput:8.2f} tokens/s, {elapsed:.3f}s")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="LLM 推理性能测试")
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2-1.5B-Instruct",
        help="模型名称或路径",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=50,
        help="测试请求数量",
    )
    parser.add_argument(
        "--output-len",
        type=int,
        default=100,
        help="输出 token 长度",
    )
    parser.add_argument(
        "--tensor-parallel",
        type=int,
        default=1,
        help="张量并行大小",
    )
    parser.add_argument(
        "--test-batch-sizes",
        action="store_true",
        help="测试不同 batch size 的影响",
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Lab 10.4: LLM 推理性能测试")
    print("=" * 60)
    
    if args.test_batch_sizes:
        benchmark_batch_sizes(args.model)
    else:
        benchmark_vllm(
            model_name=args.model,
            num_prompts=args.num_prompts,
            output_len=args.output_len,
            tensor_parallel_size=args.tensor_parallel,
        )


if __name__ == "__main__":
    main()
