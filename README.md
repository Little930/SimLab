# SimLab

用 BEHAVIOR-1K 和 OmniGibson 测量纯刚体的质量、质心、惯量与摩擦，使用 RLC-VLA 的 π0.5 策略评测物理参数变化对任务表现的影响。

## 项目结构

| 目录 | 用途 |
| --- | --- |
| [scripts](scripts) | 命令行入口 |
| [tools](tools) | 物理实验、数据分析与评测调度 |
| [method/friction_patch](method/friction_patch) | [CPU 摩擦补丁与构建](method/friction_patch/cpu/)，另保留独立 GPU 摩擦实验 |
| [method/inertia_patch](method/inertia_patch) | 为选定资产生成临时的辅助部件惯量覆盖 |
| [manifests](manifests) | 上游版本、已安装包清单和 OpenPI 差异 |
| runtime/bin | 环境与服务辅助脚本 |
| dataset、models、runs | 本地实验输入、权重和输出，均不提交到 Git |

## 准备源码

```bash
git clone --recurse-submodules https://github.com/Little930/SimLab.git ~/experiment
cd ~/experiment
git -C rlc-vla/openpi apply --check "$PWD/manifests/openpi.diff"
git -C rlc-vla/openpi apply "$PWD/manifests/openpi.diff"
```

主评测器使用根目录的 BEHAVIOR-1K。RLC-VLA 仓库中的同名子模块保留作者指定的版本。OpenPI 差异只需在干净的子模块上应用一次。

## 准备运行环境

代码依赖 Linux x86_64、Python 3.11、Isaac Sim 5.1、兼容的 NVIDIA GPU 以及 bubblewrap。环境清单记录部署时的包版本，包含多个 Python 环境的依赖，不能作为单份 requirements 文件直接安装。

请先准备本地依赖和获授权的资产。仓库只包含项目代码、补丁、版本信息及纯刚体几何索引，不含原始资产、访问密钥、已安装的 Python 环境、模型权重或评测轨迹。

- 在 `runtime/` 下准备 `behavior/` 基础环境、`omnigibson/` 仿真环境、`rlc/` 策略依赖及 `cuda-12.8/`。统一评测入口使用仿真环境的解释器。
- 将模型目录放在 `models/behavior2026_vla/`，保留 `params/` 和 `assets/`。
- 将实验清单放在 `dataset/`，可使用软链接。质量测量输入使用 `com_full/`，摩擦实验可用 `friction/queue.json` 或 `--queue` 指定清单。
- 仅编译摩擦补丁时需要把 [NVIDIA PhysX 指定版本](https://github.com/NVIDIA-Omniverse/PhysX/tree/107.3-omni-and-physx-5.6.1/physx) 的原始 physx 子目录放到 `physx/`。构建脚本会校验源码和本机库的兼容性。

```bash
cd ~/experiment
# 改为包含场景、机器人资产和 2026-challenge-task-instances 的目录
export OMNIGIBSON_DATA_PATH=/path/to/datasets
source activate.sh
```

## 运行

下列命令只检查计划和输入。全量清单覆盖 100 项任务、2,000 个公开实例。成功样本子集需要另行准备，其结果不能代表完整测试集。

```bash
bash scripts/eval_vla.sh --friction no_floor --inertia auto --subset-110 --gpu 4 --dry-run
bash scripts/eval_vla.sh --task all --dry-run
bash scripts/eval_vla.sh --subset dataset/rlc_vla_success_110/instances.csv --dry-run
bash scripts/inertia.sh --dry-run --ids mug-ppzttc
bash scripts/friction.sh --dry-run
```

下列命令会启动仿真。默认使用 CPU Dynamics 和 GPU 模型推理。双补丁使用 `--friction no_floor --inertia auto`，限定 CPU 物理，GPU 只负责推理和渲染。

```bash
GPU=0 bash scripts/mass_com.sh mug-ppzttc
bash scripts/eval_vla.sh --task turning_on_radio --gpu 0 --instance 0
```

实验输出写入 `runs/`。详细参数见 [VLA 评测](tools/vla/README.md)、[摩擦实验](tools/friction/README.md) 和 [实验约定](Agent.md)。旧版 `scripts/weighing.sh` 依赖另行提供的历史调度脚本，质量与质心实验请使用 `scripts/mass_com.sh`。
