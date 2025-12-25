# AI-System

[简体中文](./README.md)

This is an online AI System Course to help students learn the whole stack of systems that support AI, and practice them in real projects. In this course, we will use terms **AI-System** and **System for AI** alternately.

> 🆕 **2025 Update**: Added Chapter 14 "Large Language Model Systems" covering LLM training, inference optimization, vLLM, SGLang, and more. Lab environment updated to PyTorch 2.x + CUDA 12.x.

## Background

In recent years, the rapid development of artificial intelligence, especially deep learning technology, is inseparable from the continuous progress of hardware and software systems. In the foreseeable future, the development of artificial intelligence technology will still rely on a joint innovation model that combines computer systems and artificial intelligence. Computer systems are now empowering artificial intelligence with a larger scale and higher complexity. This requires not only more system innovation, but also systematic thinking and methodology. At the same time, artificial intelligence in turn provides support for the design of complex systems.

We have noticed that most of the current artificial intelligence-related courses, especially deep learning and machine learning related courses, mainly focus on related theories, algorithms or applications, but system-related courses are rare. We hope that the course of artificial intelligence systems can make artificial intelligence related education more comprehensive and in-depth, so as to jointly promote the cultivation of talents that intersect artificial intelligence and systems.


## Purpose

This course aims to help students:

1. Completely understand the computer system architecture that supports deep learning, and learn the system design under the full life cycle of deep learning through practical problems.

2. Introduce cutting-edge systems and artificial intelligence research work, including AI for Systems and Systems for AI, to help senior undergraduates and graduate students better find and define meaningful research questions.

3. Design experimental courses from the perspective of system research. Encourage students to implement and optimize system modules by operating and applying mainstream and latest frameworks, platforms and tools to improve their ability to solve practical problems, not just understanding the use of tools.

**Prerequisites:** C/C++/Python, Computer Architecture, Introduction to Algorithms

## Characteristic

The course mainly includes the following three modules:

The first part is the basic knowledge of artificial intelligence and a full-stack overview of artificial intelligence systems; and the systematic design and methodology of deep learning systems. 

The second part of the advanced courses includes the most cutting-edge systems and artificial intelligence research fields. 

The third part is the supporting experimental courses, including the most mainstream frameworks, platforms and tools, and a series of experimental projects.

The content of the first part will focus on basic knowledge, while the content of the other two parts will be dynamically adjusted with the technological progress of academia and industry. The content of the latter two parts will be organized in a modular form to facilitate adjustment or combination with other CS courses (such as compilation principles, etc.) as advanced lectures or internship projects.


## Syllabus

### [Lectures](./Lectures)

*Basic Courses*
|||||
|---|---|---|---|
|Course No.|Lecture Name|Remarks|
|1|Introduction|Overview and system/AI basics|
|2|System perspective of Systems for AI|Systems for AI: a historic view; Fundamentals of neural networks; Fundamentals of Systems for AI|
|3|Computation frameworks for DNN|Backprop and AD, Tensor, DAG, Execution graph. <br>Papers and systems: PyTorch, TensorFlow|
|4|Computer architecture for Matrix computation|Matrix computation, CPU/SIMD, GPGPU, ASIC/TPU <br>Papers and systems: Blas, TPU|
|5|Distributed training algorithms|Data parallelism, model parallelism, distributed SGD <br>Papers and systems: PipeDream|
|6|Distributed training systems|MPI, parameter servers, all-reduce, RDMA <br>Papers and systems: Horovod, DeepSpeed, FSDP|
|7|Scheduling and resource management system|Running DNN job on cluster: container, resource allocation, scheduling <br>Papers and systems: Kubeflow, OpenPAI, Gandiva|
|8|Inference systems|Efficiency, latency, throughput, and deployment <br>Papers and systems: TensorRT, TensorFlowLite, ONNX|
|||||


*Advanced Courses*
|||||
|---|---|---|---|
|Course No.|Course Name|Remarks|
|9|Computation graph compilation and optimization|IR, sub-graph pattern match, matrix multiplication and memory optimization <br>Papers and systems: XLA, MLIR, TVM, Triton|
|10|Efficiency via compression and sparsity|Model compression, sparsity, pruning|
|11|AutoML systems|Hyper parameter tuning, NAS <br>Papers and systems: Hyperband, SMAC, ENAS, AutoKeras, NNI|
|12|Reinforcement learning systems|Theory of RL, systems for RL <br>Papers and systems: A3C, RLlib, AlphaZero|
|13|Security and Privacy|Federated learning, security, privacy, AI alignment <br>Papers and systems: DeepFake|
|14|🆕 Large Language Model Systems|LLM training & inference systems, KV Cache optimization, distributed inference <br>Papers and systems: vLLM, SGLang, TensorRT-LLM, DeepSpeed-Inference|
|15|AI for systems|AI for traditional systems problems, for system algorithms <br>Papers and systems: Learned Indexes, Learned query path|
|||||


### [Labs](./Labs)

*Basic Labs*
|||||
|---|---|---|---|
|Lab No.|Lab Name|Remarks|
|Lab 1|A simple end-to-end AI example|PyTorch 2.x, TensorBoard, Profiler|
|Lab 2|Customize operators|Design and implement a customized operator in Python|
|Lab 3|CUDA implementation|Add a CUDA implementation for the customized operator|
|Lab 4|AllReduce implementation|Distributed communication optimization|
|Lab 5|Configure containers|Docker + CUDA 12.x for cloud training/inference|
|||||

*Advanced Labs*
|||||
|---|---|---|---|
|Lab No.|Lab Name|Remarks|
|Lab 6|Scheduling and resource management|OpenPAI, Kubernetes|
|Lab 7|Distributed training|Horovod, DeepSpeed|
|Lab 8|AutoML|NNI, Optuna|
|Lab 9|RL Systems|RLlib, Gymnasium|
|🆕 Lab 10|LLM Inference Systems|vLLM, SGLang deployment and optimization|
|🆕 Lab 11|LLM Efficient Fine-tuning|LoRA, QLoRA practice|
|🆕 Lab 12|LLM Quantization|GPTQ, AWQ quantization|
|||||


## Tech Stack

This course covers the following modern AI system technologies:

| Category | Tools/Frameworks |
|----------|-----------------|
| Deep Learning Frameworks | PyTorch 2.x, JAX |
| Distributed Training | DeepSpeed, FSDP, Megatron-LM |
| LLM Inference | vLLM, SGLang, TensorRT-LLM |
| Model Compression | GPTQ, AWQ, llama.cpp |
| Compilation | TVM, Triton, torch.compile |
| Cluster Management | Kubernetes, Ray, OpenPAI |
| MLOps | MLflow, Weights & Biases |


## Requirements

- **Operating System**: Ubuntu 22.04/24.04 LTS
- **Python**: 3.11+
- **PyTorch**: 2.4+
- **CUDA**: 12.4+ (for GPU labs)

For detailed environment setup, see [Labs/Prerequisites.md](./Labs/Prerequisites.md)


## Appendix

The following lists the relevant courses in the direction of artificial intelligence systems in other schools and institutions.

\<TBD>

---

# Contributing

This project welcomes contributions and suggestions.  Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit https://cla.opensource.microsoft.com.

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

# Legal Notices

Microsoft and any contributors grant you a license to the Microsoft documentation and other content
in this repository under the [Creative Commons Attribution 4.0 International Public License](https://creativecommons.org/licenses/by/4.0/legalcode),
see the [LICENSE](LICENSE) file, and grant you a license to any code in the repository under the [MIT License](https://opensource.org/licenses/MIT), see the
[LICENSE-CODE](LICENSE-CODE) file.

Microsoft, Windows, Microsoft Azure and/or other Microsoft products and services referenced in the documentation
may be either trademarks or registered trademarks of Microsoft in the United States and/or other countries.
The licenses for this project do not grant you rights to use any Microsoft names, logos, or trademarks.
Microsoft's general trademark guidelines can be found at http://go.microsoft.com/fwlink/?LinkID=254653.

Privacy information can be found at https://privacy.microsoft.com/en-us/

Microsoft and any contributors reserve all other rights, whether under their respective copyrights, patents,
or trademarks, whether by implication, estoppel or otherwise.
