# MIT License
# Copyright (c) Microsoft Corporation.

"""
Lab 11.2: LoRA 指令微调

本脚本演示如何使用 LoRA 对 LLM 进行指令微调。
"""

import argparse
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer


# 示例训练数据
SAMPLE_DATA = [
    {
        "instruction": "Translate the following English text to French.",
        "input": "Hello, how are you?",
        "output": "Bonjour, comment allez-vous?"
    },
    {
        "instruction": "Summarize the following text in one sentence.",
        "input": "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed.",
        "output": "Machine learning is an AI subset that allows systems to learn from experience."
    },
    {
        "instruction": "Answer the following question.",
        "input": "What is the capital of Japan?",
        "output": "The capital of Japan is Tokyo."
    },
    {
        "instruction": "Write a short poem about nature.",
        "input": "",
        "output": "The trees sway gently in the breeze,\nBirds sing songs among the leaves,\nNature's beauty never deceives,\nA peaceful world that never grieves."
    },
    {
        "instruction": "Explain the concept in simple terms.",
        "input": "What is photosynthesis?",
        "output": "Photosynthesis is the process by which plants convert sunlight, water, and carbon dioxide into food (glucose) and oxygen."
    },
]


def format_instruction(sample):
    """格式化指令数据为训练格式"""
    if sample["input"]:
        prompt = f"""### Instruction:
{sample["instruction"]}

### Input:
{sample["input"]}

### Response:
{sample["output"]}"""
    else:
        prompt = f"""### Instruction:
{sample["instruction"]}

### Response:
{sample["output"]}"""
    return prompt


def main():
    parser = argparse.ArgumentParser(description="LoRA 指令微调")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-1.5B-Instruct")
    parser.add_argument("--output_dir", type=str, default="./lora_output")
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--lora_rank", type=int, default=8)
    args = parser.parse_args()

    print("=" * 60)
    print("Lab 11.2: LoRA 指令微调")
    print("=" * 60)

    # 1. 加载模型和分词器
    print("\n[1/5] 加载模型...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. 配置 LoRA
    print("\n[2/5] 配置 LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 3. 准备数据集
    print("\n[3/5] 准备数据集...")
    formatted_data = [{"text": format_instruction(sample)} for sample in SAMPLE_DATA]
    dataset = Dataset.from_list(formatted_data)
    print(f"训练样本数: {len(dataset)}")
    print(f"\n示例数据:")
    print(formatted_data[0]["text"][:300] + "...")

    # 4. 配置训练参数
    print("\n[4/5] 配置训练...")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
        logging_steps=1,
        save_strategy="epoch",
        fp16=True,
        optim="adamw_torch",
        warmup_ratio=0.1,
        report_to="none",
    )

    # 5. 训练
    print("\n[5/5] 开始训练...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=512,
    )
    
    trainer.train()

    # 6. 保存模型
    print(f"\n保存模型到 {args.output_dir}...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # 7. 测试微调后的模型
    print("\n测试微调后的模型:")
    print("-" * 40)
    
    test_instruction = "Explain what is machine learning."
    test_prompt = f"""### Instruction:
{test_instruction}

### Response:
"""
    
    inputs = tokenizer(test_prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.7,
            do_sample=True,
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Instruction: {test_instruction}")
    print(f"Response: {response.split('### Response:')[-1].strip()}")

    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
