# MIT License
# Copyright (c) Microsoft Corporation.

"""
Lab 10.2: vLLM OpenAI 兼容客户端

本脚本演示如何使用 OpenAI 客户端调用 vLLM 服务。

使用前请先启动 vLLM 服务器：
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-1.5B-Instruct \
    --port 8000
"""

from openai import OpenAI


def test_completions(client: OpenAI, model: str):
    """测试 Completions API"""
    print("\n[1] 测试 Completions API:")
    print("-" * 40)
    
    response = client.completions.create(
        model=model,
        prompt="The capital of France is",
        max_tokens=50,
        temperature=0.7,
    )
    
    print(f"Prompt: The capital of France is")
    print(f"Response: {response.choices[0].text}")


def test_chat_completions(client: OpenAI, model: str):
    """测试 Chat Completions API"""
    print("\n[2] 测试 Chat Completions API:")
    print("-" * 40)
    
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is machine learning?"},
    ]
    
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=200,
        temperature=0.7,
    )
    
    print(f"User: What is machine learning?")
    print(f"Assistant: {response.choices[0].message.content}")


def test_streaming(client: OpenAI, model: str):
    """测试流式输出"""
    print("\n[3] 测试流式输出:")
    print("-" * 40)
    
    messages = [
        {"role": "user", "content": "Count from 1 to 10 slowly."},
    ]
    
    print("User: Count from 1 to 10 slowly.")
    print("Assistant: ", end="", flush=True)
    
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=100,
        stream=True,
    )
    
    for chunk in stream:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()


def test_batch_requests(client: OpenAI, model: str):
    """测试批量请求"""
    print("\n[4] 测试批量请求:")
    print("-" * 40)
    
    prompts = [
        "What is 2+2?",
        "What is the color of the sky?",
        "What is the largest planet?",
    ]
    
    for i, prompt in enumerate(prompts):
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=50,
        )
        print(f"Q{i+1}: {prompt}")
        print(f"A{i+1}: {response.choices[0].message.content.strip()}")
        print()


def main():
    print("=" * 60)
    print("Lab 10.2: vLLM OpenAI 兼容客户端")
    print("=" * 60)
    
    # 创建客户端
    client = OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="dummy",  # vLLM 不需要真实 API key
    )
    
    # 获取模型名称
    models = client.models.list()
    model = models.data[0].id
    print(f"\n使用模型: {model}")
    
    # 运行测试
    test_completions(client, model)
    test_chat_completions(client, model)
    test_streaming(client, model)
    test_batch_requests(client, model)
    
    print("\n" + "=" * 60)
    print("实验完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
