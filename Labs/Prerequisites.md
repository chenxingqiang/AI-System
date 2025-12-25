# Setup Environment

## 实验环境要求

### 操作系统

`Ubuntu 22.04 LTS x86_64` 或 `Ubuntu 24.04 LTS x86_64`

**注：** 
- Windows 用户推荐使用 WSL2 (Windows Subsystem for Linux 2)，安装 Ubuntu 22.04/24.04
- macOS 用户可以运行 CPU 版本实验，或使用云服务器进行 GPU 实验
- 推荐使用 Docker 容器化环境以确保一致性

### 编程语言

`Python 3.11+` (推荐 3.11 或 3.12)

### 深度学习框架

`PyTorch >= 2.4.0`

### CUDA 版本

`CUDA 12.4+` (配合 cuDNN 9.x)

### 硬件环境（由低到高排序）

1. 单机 CPU
2. 单机，单 GPU（推荐 NVIDIA RTX 3090/4090 或更高，显存 >= 24GB）
3. 单机，多 GPU
4. 多机，多 GPU（分布式训练实验）

**注：** 对于 LLM 相关实验（Lab 10-12），建议至少 24GB 显存的 GPU。

<br/>

## 实验环境搭建

### 方式一：使用 uv（推荐，最快）

[uv](https://github.com/astral-sh/uv) 是现代化的 Python 包管理工具，速度比 pip 快 10-100 倍。

1. 安装 uv：
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.local/bin/env
    ```

2. 创建虚拟环境并安装依赖：
    ```bash
    uv venv --python 3.11
    source .venv/bin/activate
    
    # CPU 版本
    uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    
    # GPU 版本 (CUDA 12.4)
    uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    ```

### 方式二：使用 Conda

1. 安装 Miniconda（轻量级）或 Anaconda：
    ```bash
    # Miniconda (推荐)
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    bash Miniconda3-latest-Linux-x86_64.sh -b
    source ~/miniconda3/bin/activate
    ```

2. 创建环境并安装 PyTorch：
    ```bash
    conda create -n ai-system python=3.11 -y
    conda activate ai-system
    
    # GPU 版本 (CUDA 12.4)
    conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia -y
    
    # CPU 版本
    conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
    ```

3. 验证安装：
    ```bash
    python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
    ```

### 方式三：使用 Docker（最稳定）

```bash
# 拉取官方 PyTorch 镜像
docker pull pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel

# 运行容器
docker run --gpus all -it -v $(pwd):/workspace pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel bash
```

<br/>

## 额外依赖安装

### 基础实验依赖

```bash
uv pip install tensorboard matplotlib numpy pandas scikit-learn
```

### 分布式训练依赖（Lab 4, 7）

```bash
uv pip install horovod deepspeed accelerate
```

### LLM 推理依赖（Lab 10-12）

```bash
# vLLM - 高性能 LLM 推理
uv pip install vllm

# SGLang - 结构化生成与高效推理
uv pip install "sglang[all]"

# Transformers 生态
uv pip install transformers datasets peft bitsandbytes

# 量化工具
uv pip install auto-gptq autoawq
```

### AutoML 依赖（Lab 8）

```bash
uv pip install nni optuna
```

### 强化学习依赖（Lab 9）

```bash
uv pip install gymnasium ray[rllib]
```

<br/>

## GPU 驱动安装（如需）

### NVIDIA 驱动

```bash
# Ubuntu 22.04/24.04
sudo apt update
sudo apt install nvidia-driver-550 -y
sudo reboot

# 验证
nvidia-smi
```

### CUDA Toolkit 12.4

```bash
# 使用 NVIDIA 官方安装器
wget https://developer.download.nvidia.com/compute/cuda/12.4.0/local_installers/cuda_12.4.0_550.54.14_linux.run
sudo sh cuda_12.4.0_550.54.14_linux.run

# 添加环境变量
echo 'export PATH=/usr/local/cuda-12.4/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.4/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

<br/>

## 云平台推荐

如果本地没有足够的 GPU 资源，可以使用以下云平台：

| 平台 | 特点 | 链接 |
|------|------|------|
| Google Colab | 免费 GPU (T4)，适合入门 | https://colab.research.google.com |
| Kaggle | 免费 GPU (P100/T4)，每周 30 小时 | https://www.kaggle.com |
| Lightning AI | 免费 GPU 额度，支持 VSCode | https://lightning.ai |
| Lambda Labs | 按需 GPU 租用，价格实惠 | https://lambdalabs.com |
| RunPod | 社区 GPU 租用，灵活定价 | https://www.runpod.io |
| Vast.ai | 最便宜的 GPU 租用选项 | https://vast.ai |

<br/>

## 常见问题

### Q: CUDA out of memory 错误怎么办？

A: 尝试以下方法：
1. 减小 batch size
2. 使用梯度累积
3. 启用混合精度训练 (`torch.cuda.amp`)
4. 使用梯度检查点 (`torch.utils.checkpoint`)

### Q: 如何查看 GPU 使用情况？

A: 
```bash
# 实时监控
watch -n 1 nvidia-smi

# 或使用 nvitop（更友好的界面）
uv pip install nvitop
nvitop
```

### Q: PyTorch 无法检测到 GPU？

A: 检查以下几点：
1. 确认 NVIDIA 驱动已安装：`nvidia-smi`
2. 确认 CUDA 版本与 PyTorch 版本匹配
3. 确认安装的是 GPU 版本的 PyTorch
