# MIT License
# Copyright (c) Microsoft Corporation.

"""
Lab 10.3: SGLang 结构化生成

本脚本演示 SGLang 的核心功能：
- 结构化输出（JSON）
- 多轮对话
- 并行采样
- 前缀缓存

使用前请先启动 SGLang 服务器：
python -m sglang.launch_server --model-path Qwen/Qwen2-1.5B-Instruct --port 30000
"""

import sglang as sgl
from pydantic import BaseModel
from typing import Optional


# ============================================================
# 定义数据模型
# ============================================================

class PersonInfo(BaseModel):
    """人物信息结构"""
    name: str
    age: int
    occupation: str
    city: Optional[str] = None


class MovieReview(BaseModel):
    """电影评论结构"""
    title: str
    rating: int  # 1-10
    summary: str
    recommend: bool


# ============================================================
# SGLang 函数定义
# ============================================================

@sgl.function
def simple_qa(s, question: str):
    """简单问答"""
    s += sgl.user(question)
    s += sgl.assistant(sgl.gen("answer", max_tokens=200))


@sgl.function
def multi_turn_conversation(s, questions: list):
    """多轮对话"""
    s += sgl.system("You are a helpful AI assistant.")
    
    for i, question in enumerate(questions):
        s += sgl.user(question)
        s += sgl.assistant(sgl.gen(f"answer_{i}", max_tokens=150))


@sgl.function
def extract_person_info(s, text: str):
    """提取人物信息（结构化输出）"""
    s += sgl.user(f"""Extract person information from the following text and output as JSON:

Text: {text}

Output JSON with fields: name, age, occupation, city (optional)""")
    
    s += sgl.assistant(sgl.gen("json_output", max_tokens=200))


@sgl.function
def generate_movie_review(s, movie_name: str):
    """生成电影评论（结构化输出）"""
    s += sgl.user(f"""Write a brief movie review for "{movie_name}" in JSON format.

Include these fields:
- title: movie title
- rating: 1-10 score
- summary: one sentence summary
- recommend: true/false""")
    
    s += sgl.assistant(sgl.gen("review", max_tokens=200))


@sgl.function
def chain_of_thought(s, question: str):
    """思维链推理"""
    s += sgl.user(f"""Solve this step by step:

{question}

First, show your reasoning step by step, then give the final answer.""")
    
    s += sgl.assistant(sgl.gen("reasoning", max_tokens=300))


# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 60)
    print("Lab 10.3: SGLang 结构化生成")
    print("=" * 60)

    # 初始化运行时
    print("\n[1/5] 初始化 SGLang 运行时...")
    try:
        runtime = sgl.Runtime(model_path="Qwen/Qwen2-1.5B-Instruct")
        sgl.set_default_backend(runtime)
        print("运行时初始化成功！")
    except Exception as e:
        print(f"无法初始化本地运行时，尝试连接远程服务器...")
        sgl.set_default_backend(sgl.RuntimeEndpoint("http://localhost:30000"))
        print("已连接到 SGLang 服务器！")

    # 测试 1: 简单问答
    print("\n[2/5] 测试简单问答:")
    print("-" * 40)
    state = simple_qa.run(question="What is deep learning?")
    print(f"Q: What is deep learning?")
    print(f"A: {state['answer']}")

    # 测试 2: 多轮对话
    print("\n[3/5] 测试多轮对话:")
    print("-" * 40)
    questions = [
        "What is Python?",
        "What are its main uses?",
        "How does it compare to Java?",
    ]
    state = multi_turn_conversation.run(questions=questions)
    for i, q in enumerate(questions):
        print(f"Q{i+1}: {q}")
        print(f"A{i+1}: {state[f'answer_{i}']}")
        print()

    # 测试 3: 信息提取
    print("\n[4/5] 测试结构化信息提取:")
    print("-" * 40)
    text = "John Smith is a 35-year-old software engineer who lives in San Francisco."
    state = extract_person_info.run(text=text)
    print(f"输入文本: {text}")
    print(f"提取结果: {state['json_output']}")

    # 测试 4: 生成结构化评论
    print("\n[5/5] 测试结构化评论生成:")
    print("-" * 40)
    state = generate_movie_review.run(movie_name="Inception")
    print(f"电影: Inception")
    print(f"评论: {state['review']}")

    print("\n" + "=" * 60)
    print("实验完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
