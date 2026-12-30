# 实验目录约定

1. 所有实验产物只写入 `runs/<实验名>_<时间戳>/`。每次新建独立目录，日志、原始数据、图表、视频、缓存、探针、临时脚本和重试版本都放在本次目录中。根目录不落日志，原始记录不覆盖。
2. 每个实验只在 `tools/<实验名>/` 保留一份已验证的最简实现和必要依赖。调试副本、历史版本与中间输出放在 `runs/`。统一从 `scripts/` 启动，避免在源码目录生成缓存。

## 实验入口

- `bash scripts/mass_com.sh trophy-zoolef jar_of_peppercorns-gkakwk` 自动按尺寸分组，每组常驻测量。主程序为 `tools/mass_com/resident_com.py`，选台与虚拟量程见同目录 `bench.py`。每个姿态的 `meter.range_kg` 为单支点量程，`stock_overload` 记录原版表头是否过载。质量与质心由原始支撑力计算。
- `bash scripts/mass_com.sh --micro straight_pin-ohhsqc postage_stamp-yszkpy` 使用微型秤台。默认 GPU 0，可用 GPU 环境变量更改。
- `python -B tools/mass_com/replay_resident.py runs/<批次目录>` 从原始力序列复算。两种实验使用的 DigitalScale 不同，分别保留在对应实验目录下。
- `bash scripts/inertia.sh --dry-run` 预检纯刚体惯量队列。`bash scripts/inertia.sh --run --ids mug-ppzttc` 在 0 号卡实测，省略 --ids 时处理清单内输入齐全的模型。默认读取 `~/experiment/dataset/com_full`，可用 `--inputs runs/<质量质心批次目录>` 指定本次测量来源。
- `bash scripts/inertia.sh --status runs/<惯量队列目录>` 查看进度，换成 `--resume` 续跑。`bash scripts/inertia.sh --replay runs/<惯量队列目录>/batches/<批次>` 在新目录内复算，不覆盖旧结果。
- `bash scripts/inertia.sh --run --physx --gpus 0 --batch 32` 按清单运行惯量测量。装夹输入取自加载后的 PhysX 质量和质心，按根部件局部坐标汇总所有固定连接部件。与外部称重输入分开建队列，状态和续跑自动沿用原来源。惯量参考值只在采样完成后读取。
- `bash scripts/friction.sh --full --gpus 0 1 2 3` 运行四卡纯刚体动静摩擦评测，默认先验证 10 件，三块标准物体独立记录。`--dry-run` 预筛，`--run mug-ppzttc` 单批，`--status`、`--report`、`--resume` 分别对全量目录查询、汇总和续跑。`--replay` 复算单批原始轨迹。源码与说明位于 `tools/friction/`。多部件合并法向力，静态结果为起滑比，特殊运动单列。

## VLA 双补丁评测

- 统一入口为 `scripts/eval_vla.sh --friction no_floor --inertia auto --subset-110 --gpu 4 --dry-run`。按实际可用卡选择 GPU。正式运行去掉预演参数，也可用 `--shard-110 1` 替换 `--subset-110`。
- 双补丁固定为 CPU 物理。GPU 继续执行 JAX 与相机渲染。源码见 tools/vla 与 method/friction_patch/cpu，惯量逻辑见 method/inertia_patch。评测不依赖历史实验目录。部署时另带 CPU 插件二进制和构建元数据。
