# AutoDL 远程计算资源文档

> 生成时间：2026-12-20  
> 用途：弱点驱动的大模型自我提升方法实验（SIRL 小模型推理与后续训练）

---

## 1. 连接信息

| 项目 | 值 |
|---|---|
| 主机地址 | `connect.cqa1.seetacloud.com` |
| SSH 端口 | `39733` |
| 用户名 | `root` |
| 容器主机名 | `autodl-container-zams9c3wc5-5313e99d` |
| 操作系统 | Ubuntu 22.04 LTS (`Linux 5.15.0-78-generic x86_64`) |
| SSH 命令 | `ssh -p 39733 root@connect.cqa1.seetacloud.com` |

---

## 2. 硬件与容器配额

| 资源类型 | 容器可用配额 | 宿主机物理规格 | 备注 |
|---|---|---|---|
| **GPU** | **1 × NVIDIA RTX 6000D**（85,651 MiB ≈ 83.6 GiB 显存） | Blackwell 架构，Compute Capability `sm_120` | Driver `595.71.05`，支持 CUDA 最高 `13.2`；TDP 600W |
| **CPU** | **24 vCPU**（cgroup `cpu.max: 2400000 100000`） | 2 × Intel Xeon Platinum 8568Y+（96 物理核 / 192 线程） | 支持 AVX-512 / BF16 / AMX |
| **内存 (RAM)** | **120 GiB**（cgroup `memory.max: 128849018880`） | 1.0 TiB | 无 Swap |
| **共享内存 (`/dev/shm`)** | **60 GiB** | — | 足够 vLLM / 多进程推理使用 |

---

## 3. 存储与目录布局

| 挂载点 | 设备 | 总容量 | 已用 | 可用 | 使用建议 |
|---|---|---|---|---|---|
| `/`（系统盘） | `overlay` | 30 GiB | 9.7 GiB | **21 GiB** | 已清理旧环境与日志；仍建议将模型、新 Conda 环境与大缓存放数据盘 |
| `/root/autodl-tmp`（数据盘） | `/dev/md0` | **200 GiB** | < 1 MiB | **200 GiB** | **主实验盘**：存放新 Conda 环境、SIRL 模型权重、数据集、推理输出与缓存 |
| `/autodl-pub/data`（公共数据） | `AutoFS:fs1` | 4.0 TiB | 2.6 TiB | 1.5 TiB | 只读公共数据区 |

### 推荐数据盘目录规划（`/root/autodl-tmp/weakness_rsi/`，已创建并同步）

- `/root/autodl-tmp/conda_envs/sirl_cu128/`：新建的 Python 3.11 + `vllm 0.35.0`（支持 `sm_120` / CUDA 12.8）+ `gurobipy` 环境
- `/root/autodl-tmp/models/SIRL-Gurobi/`：SIRL-Gurobi（`oneday88/SIRL-7B`，与 `chenyitian-shanshu/SIRL-Gurobi` 字节级一致，约 15.2 GB）
- `/root/autodl-tmp/weakness_rsi/data/probe/`：论文初始探测数据集（627 题 `questions.jsonl` + `manifest.json`）
- `/root/autodl-tmp/weakness_rsi/configs/prompts/`：基础推理 prompt 配置（`sirl_base_inference.json`）与结构化辅助 prompt（`structural_assistance.json`）
- `/root/autodl-tmp/weakness_rsi/scripts/`：vLLM 启动脚本（`start_vllm_sirl.sh`）、推理冒烟测试脚本（`test_sirl_inference.py`）及下载/安装脚本
- `/root/autodl-tmp/weakness_rsi/outputs/`：模型推理结果
- `/root/autodl-tmp/weakness_rsi/logs/`：下载、安装与 vLLM 服务日志
- `/root/autodl-tmp/cache/`：`HF_HOME`、`MODELSCOPE_CACHE`、`PIP_CACHE_DIR` 等缓存

---

## 5. 常用远程操作命令

### 5.1 查看后台下载与环境安装进度

```bash
# 查看模型下载进度（完成标志：download_model.status）
tail -n 10 /root/autodl-tmp/weakness_rsi/logs/download_model_ms.log
ls -lh /root/autodl-tmp/models/SIRL-Gurobi/

# 查看 sirl_cu128 环境安装进度（完成标志：setup_env.status）
tail -n 20 /root/autodl-tmp/weakness_rsi/logs/setup_env3.log
```

### 5.2 启动 SIRL-Gurobi 推理服务（vLLM OpenAI 兼容接口）

```bash
nohup bash /root/autodl-tmp/weakness_rsi/scripts/start_vllm_sirl.sh \
  > /root/autodl-tmp/weakness_rsi/logs/vllm_sirl.log 2>&1 &

# 检查服务是否就绪
curl http://127.0.0.1:8900/v1/models
```

### 5.3 运行单题探测推理 + Gurobi 执行验证

```bash
/root/autodl-tmp/conda_envs/sirl_cu128/bin/python \
  /root/autodl-tmp/weakness_rsi/scripts/test_sirl_inference.py \
  --question-id 3 --exec-code
```

---

## 4. 软件环境与已知兼容性问题

### 4.1 预装软件（位于系统盘 `/root/miniconda3`）

| 环境 | 路径 | Python | PyTorch | vLLM | 状态 |
|---|---|---|---|---|---|
| `base` | `/root/miniconda3` | 3.10 | `2.7.1+cu126` | `0.10.1.1` | 镜像基础环境（不兼容 `sm_120`，仅用于 Jupyter / TensorBoard / 下载工具） |
| `sirl_cu128` | `/root/autodl-tmp/conda_envs/sirl_cu128` | 3.11 | `cu128`（随 vLLM 安装） | `0.35.0` | **新建实验环境**，适配 RTX 6000D (`sm_120`) + `gurobipy` |

> 注：原系统盘中不兼容 `sm_120` 的旧环境 `sirl7b_train`（8.6 GiB）及旧实验目录 `/root/experiments`、`round3_*.log` 等遗留文件已清理。

### 4.2 系统盘保留项

- `/root/miniconda3`：镜像基础 Conda 环境（供系统默认 JupyterLab、TensorBoard 及 ModelScope 下载脚本使用）
- `/root/hfd.sh`：HuggingFace 下载辅助脚本
- 后台默认运行服务：JupyterLab、TensorBoard（端口 `6007`）

### 4.3 网络与镜像

- AutoDL 学术加速（`/etc/network_turbo`）已停止维护。
- 实测直连可用镜像：
  - HuggingFace 镜像：`https://hf-mirror.com`（HTTP 200）
  - ModelScope：`https://modelscope.cn`（HTTP 200）
