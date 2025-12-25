# Labs

The labs consist of basic labs and advanced labs. In this session, we designed experimental courses from the perspective of system research. 

Encourage students to implement and optimize system modules by operating and applying mainstream and latest frameworks, platforms and tools to improve their ability to solve practical problems, not just understanding the use of tools.

> 🆕 **2025 更新**: 新增 Lab 10-12，涵盖 LLM 推理（vLLM、SGLang）、高效微调（LoRA、QLoRA）和量化部署（GPTQ、AWQ）。实验环境已更新至 PyTorch 2.x + CUDA 12.x。

## Target users

* Junior and Senior students in colleges
* Graduate students

## Experimental design goals

This experimental course is designed from the perspective of system research. Through the operation and application of mainstream and latest frameworks, platforms and tools, students are encouraged to implement and optimize system modules to improve their ability to solve practical problems, rather than just understanding the use of tools.

## Experimental design features

1. Provide a unified framework, platform and tools.
   
2. Design an operable experiments content.
   
3. The experiment content of universal design is convenient to deepen and improve according to the characteristics of the universities.
   
4. Get started with practical engineering projects and deepen the understanding of AI systems.

## Environment Setup

请参考 [Prerequisites.md](./Prerequisites.md) 配置实验环境：

- **Python**: 3.11+
- **PyTorch**: 2.4+
- **CUDA**: 12.4+ (GPU 实验)

## Contents

### Basic Labs

|||||
|---|---|---|---|
|Lab No.|Lab Name|Remarks|
|Prerequisites|[Setup Environment](./Prerequisites.md)| Setup environment for the experiments |
|Lab 1|[A simple end-to-end AI example](./BasicLabs/Lab1/README.md)|Understand the systems from debug info and system logs|
|Lab 2|[Customize operators](./BasicLabs/Lab2/README.md)|Design and implement a customized operator (both forward and backward) in python|
|Lab 3|[CUDA implementation](./BasicLabs/Lab3/README.md)|Add a CUDA implementation for the customized operator|
|Lab 4|[AllReduce implementation](./BasicLabs/Lab4/README.md)|Improve AllReduce on Horovod|
|Lab 5|[Configure containers](./BasicLabs/Lab5/README.md)|Configure Docker containers for training and inference|
|||||


### Advanced Labs

|||||
|---|---|---|---|
|Lab No.|Lab Name|Remarks|
|Lab 6|[Scheduling and resource management](./AdvancedLabs/Lab6/README.md)|Get familiar with OpenPAI or Kubernetes|
|Lab 7|[Distributed training](./AdvancedLabs/Lab7/README.md)|Try different kinds of all reduce implementations|
|Lab 8|[AutoML](./AdvancedLabs/Lab8/README.md)|Search for a new neural network structure for Image/NLP tasks|
|Lab 9|[RL Systems](./AdvancedLabs/Lab9/README.md)|Configure and get familiar with RLlib|
|🆕 Lab 10|[LLM Inference Systems](./AdvancedLabs/Lab10/README.md)|Deploy and optimize LLM inference with vLLM and SGLang|
|🆕 Lab 11|[LLM Efficient Fine-tuning](./AdvancedLabs/Lab11/README.md)|Fine-tune LLMs with LoRA and QLoRA|
|🆕 Lab 12|[LLM Quantization](./AdvancedLabs/Lab12/README.md)|Quantize LLMs with GPTQ and AWQ|
|||||

## Tech Stack

| Category | Tools |
|----------|-------|
| Deep Learning | PyTorch 2.x |
| Distributed Training | DeepSpeed, Horovod, FSDP |
| LLM Inference | vLLM, SGLang, TensorRT-LLM |
| Quantization | GPTQ, AWQ, bitsandbytes |
| Fine-tuning | PEFT, TRL |
| AutoML | NNI, Optuna |
| Containers | Docker, Kubernetes |
