# 用 RLC VLA 做物理补丁评测

单任务、指定子集和全量评测共用 `scripts/eval_vla.sh`。主进程先构建任务清单、准备本次共享的补丁。每张参与评测的卡使用一个独立端口和常驻的 GPU 策略服务，同一任务分配到同一卡的完整批次共用一个仿真进程，不足一批的实例单独启动。首批按显卡顺序分配，后续由空闲的卡领取。退出时关闭本次服务。先用 `nvidia-smi` 查看可用显存。

## 运行

```bash
cd ~/experiment
args=(--task turning_on_radio --instance 0 --gpu 3)

# CPU 物理、GPU 推理与渲染，每卡一个环境，每项两个公开实例
scripts/eval_vla.sh --tasks all --instances 0,1 --gpus 0,1,2,3,4,5,6,7 --dynamics cpu

# 仅校验两端依赖、权重目录与补丁挂载，不载入权重，不启动物理仿真
scripts/eval_vla.sh "${args[@]}" --dynamics gpu --friction no_floor --inertia radio-wxnicr --check

# 真实模型短测，同时开启两个补丁并录制视频
scripts/eval_vla.sh "${args[@]}" --dynamics gpu --friction no_floor --inertia radio-wxnicr --max-steps 12 --video

# 两卡短测，每卡一个公开实例
scripts/eval_vla.sh --tasks turning_on_radio --instances 0,1 --gpus 2,3 \
    --dynamics gpu --friction no_floor --inertia auto --max-steps 12

# 仅检查全量清单，无编译、无模型、无仿真。正式执行时才去掉 --dry-run
scripts/eval_vla.sh --tasks all --instances all --gpus 0,2,3 \
    --dynamics gpu --friction no_floor --inertia auto --dry-run
```

- `--task` / `--tasks`、`--instance` / `--instances`、`--gpu` / `--gpus` 均支持空格或逗号分隔的列表。指定任务名时默认实例 0，`--tasks all` 默认每项 20 个公开实例。实例选择应用到每个选中的任务。默认使用环境变量 GPU 或卡 2。
- `--num-envs` 默认 1。大于 1 时，同一任务的多个实例按官方批评测方式运行，最后一批按实际大小运行。单端口 WebSocket 共享批次时间预算。更改并行度可能影响超时率，比较实验时保持一致。
- `--dry-run` 只核对实例文件并生成清单。`--check` 会真实准备补丁，每张参与的卡取首批做导入、模型目录与挂载检查，不启动物理仿真、不加载权重。两者都不产生任务成绩。

公开实例使用 0 到 19 的索引，示例中的索引 0 对应实例 301。任务名见 `$OMNIGIBSON_DATA_PATH/2026-challenge-task-instances/metadata/B100_task_misc.csv`。省略 `--max-steps` 时由评测器设置步数上限。WebSocket 评测沿用官方时间预算，每轮可用 `max_steps` 秒，1,000 步对应 1,000 秒。旧环境变量不再生效，`--time-multiplier` 仅接受 1。

## 按成功实例子集评测

使用 `--subset` 替代 `--tasks` 和 `--instances`，对指定任务逐项读取清单中的实例编号。以下命令只生成调度计划。

```bash
bash scripts/eval_vla.sh --subset dataset/rlc_vla_success_220/instances.csv --gpus 0,1,2,3,4,5,6,7 --dry-run
```

该清单为 RLC 纯 VLA 公开轨迹中满足完成条件的 62 个任务、220 个实例。筛选方法和适用范围见 `dataset/rlc_vla_success_220/README.md`。脚本验证编号、索引、官方场景模板与状态文件的 SHA-256，将清单存入本次输出目录的 `subset.csv`。正式运行时去掉 `--dry-run`。子集成绩仅适用于这批筛选过的实例。

## 场景复用和相机渲染

- 每个任务的一个仿真进程可连续运行多个实例。进程启动后通过 RLC 的 `SlotEvaluator` 为每个环境保存独立的初始场景快照。每次加载前清理辅助抓取，复用时先恢复初始场景和仿真端 Python、NumPy、PyTorch CPU/CUDA 随机数状态，再加载新实例。更换任务时重新启动仿真。模型的 JAX 随机数按原有策略服务逻辑推进。
- 每次重置额外渲染 3 次。之后每个动作步都按官方 `_apply_actions` 渲染并传输相机观测。灯光任务保留同步灯光后的额外渲染。`--video` 只决定是否保存视频。模型重新预测的间隔由策略决定，目前为 13 个动作步。
- `config.json` 记录 `scene_restore`、`num_rerenders_on_reset` 和 `render_every`。在 `sim.log` 查看 `Loaded instance` 的 `restored`，首次使用环境为 `False`，复用为 `True`。`policy.log` 每步的 `rgb 3` 表示策略收到三路 RGB 字段，不代表三幅图像内容都发生了改变。
- 任务调度、时间预算、动作步进与评分仍由当前环境的官方评测器和本项目启动脚本负责。对照时请单独保留旧版跳帧结果，不要与逐步渲染的结果合并统计。

## 分别验证两个补丁

```bash
# 以下命令使用上面的 args 数组
scripts/eval_vla.sh "${args[@]}" --dynamics gpu            # NVIDIA 原装库
scripts/eval_vla.sh "${args[@]}" --dynamics gpu --friction baseline       # 兼容构建，保留下限
scripts/eval_vla.sh "${args[@]}" --dynamics gpu --friction no_floor       # 兼容构建，取消下限
scripts/eval_vla.sh "${args[@]}" --inertia radio-wxnicr    # 原装库，仅改按钮辅助部件惯量
```

- `stock` 直接使用安装库。选择 `baseline` 或 `no_floor` 时，入口调用 `method/friction_patch/build.sh`，把 `~/experiment/physx` 复制到本次实验的临时目录，校验原版后现场编译。两组应用相同兼容性调整，只有 `no_floor` 删除两处摩擦下限。编译失败时中止。库只在当前仿真进程树内只读挂载。正常退出后删除临时构建，保留日志和库摘要。`--check` 同样执行所选编译及挂载，但不验证实际物理后端。
- 惯量补丁默认关闭。可传 `--inertia 类别-模型 类别-模型` 或 `--inertia-file assets.txt`。`--inertia auto` 从选定公开场景模板收集并去重全部模型，包含非目标物体。沿用 `method/inertia_patch` 的辅助部件匹配规则。全部跳过时脚本中止。挂载成功只能说明该资产文件可供仿真加载。
- 每次调用只生成一份所选的摩擦库和一套惯量 USD。所有卡的所有批次共用同一批文件，仿真进程只读挂载。由主进程等待所有工作进程结束后回收临时目录。独立调用两次脚本会分别构建。
- 一次同时开启两项可以检查兼容性。研究单个补丁的影响时，每次只改变一项，固定任务、实例、模型、步数及时间预算。

## 环境与记录

统一入口激活 `~/experiment/activate.sh`。策略和仿真都使用 `~/experiment/runtime/omnigibson/bin/python` 和 BEHAVIOR-1K 提交 `fe66cc74`。评测入口为 `omnigibson.eval.eval.main`，使用 `public_test` 和一次 rollout。仿真端和策略端在基础环境之后追加 RLC 依赖路径，以便直接使用作者的场景恢复逻辑。仅策略端加载 VLA 权重，使用 `~/experiment/rlc-vla/models/behavior2026_vla`，仅监听本机动态端口。原有 RLC 独立启动方式保持不变。

默认 `--dynamics cpu`，物理求解和 MBP 碰撞粗检测使用 CPU。推理和渲染仍使用 GPU。选择 `--dynamics gpu` 启用 GPU Dynamics 和 GPU 碰撞粗检测。摩擦力补丁和对照编译库仅支持 GPU 物理。两种模式都能使用惯量补丁。`gpu_wrapper.VerifiedDynamicsWrapper` 在环境创建后核对实际物理后端，GPU 模式还核对已加载的动态库。未通过核对则停止。后端检查不能证明每个接触点都执行了某段 CUDA 代码。

每次输出目录见终端第一行的 `~/experiment/runs/vla_*`。单批次沿用原目录。多批次时，策略日志在 `gpu<卡号>/`，仿真日志与官方结果在 `jobs/<任务名>/<批次首实例ID>/`。原始结果包含步数、成功与否、失败原因和各项指标。

| 文件 | 用途 |
| --- | --- |
| `manifest.json`、`patches.json` | 本次清单、使用的卡和共享构建的路径、SHA-256、inode |
| `assets.txt`、`inertia.log`、`inertia.json` | 自动收集的模型清单、准备日志和原始惯量字段 |
| `summary.json` | 完成数、成功数、官方错误数和缺失清单，完整时附实例成功率及 Q 均值 |
| `config.json` | 参数、物理卡 UUID、PhysX 文件和运行选项 |
| `policy_env.json`、`sim_env.json` | 脚本核对的基础模块路径、版本、评测器摘要及数据位置 |
| `model.json`、`policy.log` | 权重目录、推理设备、模型源码提交、动作维度 |
| `mounts.json` | 各批次校验过的物理库和挂载资产 |
| `dynamics.json` | 实际 GPU Dynamics 开关、碰撞粗检测后端和求解器 |
| `physx.map` | 仅 GPU 物理模式，正式启动时从进程内存映射读到的 PhysX GPU 库 |
| `build.log`、`build.path` | 现场编译的日志和临时目录记录，目录退出后回收 |
| `sim.log`、`json/`、`videos/` | 评测日志、逐次结果、可选录像 |

脚本正常结束表示评测流程完成。官方记录的超时、策略失败计入结果，不自动重试。仿真崩溃、后端验证失败或结果缺失会中止批次并报告缺失。任务是否成功以结果 JSON 中的 `success` 和 `q_score.final` 为准。实例均值只用于核对，正式评分沿用官方工具。短测不能用于报告完整任务成绩。
