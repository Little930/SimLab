# CPU 摩擦补丁

从项目根目录执行 scripts/eval_vla.sh。默认 stock 使用安装库，无需编译或覆盖物理插件。--friction no_floor 加载修正后的 CPU 插件。添加 --inertia auto 可同时启用惯量修正。CPU 使用 MBP 和 TGS，GPU 负责相机渲染和模型推理。

| 文件 | 用途 |
|---|---|
| omni.tar.gz | 与此环境匹配的源码归档 |
| kit_compat.patch | Kit 单卡上下文适配 |
| cpu_no_floor.patch | 去除 DyTGSContactPrep.cpp 扩展接触路径的法向冲量下限，保留资产摩擦系数 |
| build_cpu.sh | 只构建 no_floor 版 SDK 和插件 |
| builds/no_floor/ | 评测加载的 libomni.physx.plugin.so 和 build.json |

适用版本为 Isaac Sim 5.1、omni.physx 107.3.26、Kit 107.3.3+isaac.229672.69cbf6ad.gl。项目忽略 .so 和归档，迁机时需同步二进制和源码包。在本目录执行 sha256sum -c SHA256SUMS 核验文件。

## 重新构建

在此目录运行 bash build_cpu.sh。可用第一参数指定同一摘要的源码包。需要 Linux x86_64、GCC/G++ 11、CMake、完整 NVIDIA Kit SDK、Packman 构建依赖与下载权限。脚本解压源码，应用两个补丁，编译一次 SDK 和插件，并在 runs/physx_cpu_*/no_floor/ 写入库和元数据。不会自动覆盖正式插件。验证后将库与 build.json 一同部署至 builds/no_floor/，更新 SHA256SUMS。
