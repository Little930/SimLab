# VLA 双补丁使用 [CPU 版本](cpu/README.md)

以下 GPU 脚本仅供独立摩擦实验，不能与惯量补丁联合用于 VLA。

# PhysX GPU 兼容构建

适用于 BEHAVIOR 2026 环境，Isaac Sim 5.1.0，omni.physx 107.3.26，Linux x86_64，sm_86 或 sm_89，CUDA 12.8，GCC 9.5，Profile。run.sh 校验本机原装 GPU 库和构建产物，仅在子进程挂载命名空间中只读覆盖目标库。它不分配 GPU，继续沿用调用方的设备选择。直接启动 Python 仍使用原装库。

评测入口从本批所选 GPU 读取计算能力，为同一架构编译一次。单独执行 build.sh 时默认查询 GPU 0，也可通过 GPU 指定卡号。混用 8.6 和 8.9 的批次需按架构拆开。

## 生成并使用本次构建

在自己的实验目录执行，最后的 Python 命令换成实际实验入口。

    source ~/experiment/activate.sh
    method=~/experiment/method/friction_patch
    build=$(bash "$method/build.sh" no_floor) && bash "$method/run.sh" "$build" python experiment.py

## 重新构建

    cd ~/experiment/method/friction_patch
    bash build.sh no_floor

默认从 `~/experiment/physx/` 复制原版源码到 `runs/` 的独立目录。第二个参数也可指定原版源码归档。构建前校验副本中全部文件的内容和路径，要求与 NVIDIA 标签 107.3-omni-and-physx-5.6.1 的 physx 子目录一致。兼容性修改、摩擦补丁、编译均只在副本进行。直接调用 build.sh 时保留构建目录，首行输出供 run.sh 使用。通过 scripts/eval_vla.sh 调用时，每次现场构建，正常退出后清理本次临时构建树，保留编译日志和库摘要。

## 构建兼容性

构建脚本将 PxContactBuffer::MAX_CONTACTS 从该标签的 256 对齐至 255。每条记录 80 字节。原装插件读取 PxcNpThreadContext 中 mLocalChangeTouch 的偏移是 0x5e38，原始公开标签的构建为 0x5e88。编译时检查相关布局。此配置仅针对上述安装，不能据此假设其他版本兼容。

no_floor 应用 no_floor.patch，仅删除 solver.cuh 中 PGS 和 TGS 的两处下限。原法向接触求解、摩擦系数、资产、关节和 CPU 分支保持不变。使用这些 GPU 路径的机器人接触也可能受影响。尚未验证机器人策略、全量评测或极端接触数场景。
