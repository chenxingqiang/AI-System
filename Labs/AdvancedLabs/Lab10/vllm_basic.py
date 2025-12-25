# MIT License
# Copyright (c) Microsoft Corporation.

"""
Lab 10.1: vLLM 基础使用

本脚本演示 vLLM 的基本功能：
- 模型加载
- 批量推理
- 采样参数配置
"""

from vllm import LLM, SamplingParams


def main():
    print("=" * 60)
    print("Lab 10.1: vLLM 基础使用")
    print("=" * 60)

    # 1. 加载模型
    # 使用较小的模型进行演示，实际使用可换成更大的模型
    print("\n[1/4] 加载模型...")
    llm = LLM(
        model="Qwen/Qwen2-1.5B-Instruct",  # 使用 1.5B 模型便于测试
        trust_remote_code=True,
        gpu_memory_utilization=0.8,  # 使用 80% GPU 内存
    )
    print("模型加载完成！")

    # 2. 配置采样参数
    print("\n[2/4] 配置采样参数...")
    sampling_params = SamplingParams(
        temperature=0.7,  # 温度参数，控制随机性
        top_p=0.9,  # nucleus sampling
        max_tokens=256,  # 最大生成 token 数
        stop=["<|endoftext|>", "<|im_end|>"],  # 停止词
    )
    print(f"采样参数: temperature={sampling_params.temperature}, "
          f"top_p={sampling_params.top_p}, max_tokens={sampling_params.max_tokens}")

    # 3. 批量推理
    print("\n[3/4] 执行批量推理...")
    prompts = [
        "What is artificial intelligence?",
        "Explain machine learning in simple terms.",
        "What is the difference between AI and ML?",
    ]

    outputs = llm.generate(prompts, sampling_params)

    # 4. 输出结果
    print("\n[4/4] 推理结果:")
    print("-" * 60)
    for i, output in enumerate(outputs):
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"\n[Prompt {i+1}]: {prompt}")
        print(f"[Response]: {generated_text.strip()}")
        print("-" * 60)

    # 5. 演示不同采样策略
    print("\n[Bonus] 对比不同采样策略:")
    
    test_prompt = "Write a short poem about AI:"
    
    # Greedy decoding
    greedy_params = SamplingParams(temperature=0, max_tokens=100)
    greedy_output = llm.generate([test_prompt], greedy_params)[0]
    
    # High temperature
    creative_params = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=100)
    creative_output = llm.generate([test_prompt], creative_params)[0]
    
    print(f"\n[Greedy (temperature=0)]:")
    print(greedy_output.outputs[0].text.strip())
    
    print(f"\n[Creative (temperature=1.0)]:")
    print(creative_output.outputs[0].text.strip())

    print("\n" + "=" * 60)
    print("实验完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
