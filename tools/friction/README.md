# BEHAVIOR-1K 纯刚体水平拉力实验

## 运行

在 `~/experiment` 下运行。入口为 `scripts/friction.sh`，源码位于 `tools/friction`，仿真使用项目根目录的 `activate.sh`。

```bash
bash scripts/friction.sh --dry-run
bash scripts/friction.sh --run mug-ppzttc jar_of_peppercorns-gkakwk --gpus 0
bash scripts/friction.sh --full --gpus 0 1 2 3 --batch 509
```

四卡全量先在指定的首张卡上验证 10 件物体，并将其计入全量。其余 4,732 件按文件大小分摊到 12 批，每批 394～395 件，另有 3 个标准块。每卡至多一个实例。--batch 限制每批原生物体数，默认 509。启动需至少 5600 MiB 空闲显存。默认使用与原始全量批次核对过的 dataset/friction/queue.json。使用 --events 重新筛选还需要原始复测目录。可显式指定 --queue 路径。

```bash
# RUN 为入口打印的全量目录，BATCH 为包含 items.json 与轨迹的单批目录
bash scripts/friction.sh --status "$RUN"
bash scripts/friction.sh --report "$RUN"
bash scripts/friction.sh --replay "$BATCH"
bash scripts/friction.sh --resume "$RUN" --gpus 0 1 2 3
```

运行时可查询或汇总已验收结果。向全量目录放置 STOP 文件后，不再发新批，当前批次继续到结束。续跑前移除 STOP 并核对上一次的调度及 GPU 子进程已退出。已验收批次和验证批次按 ID 跳过，未通过的批次保留原始日志且拆分重试。不要把单批目录作为 --resume 的输入。--replay 在独立目录重新读取原始轨迹，无需 GPU。

## 代码和数据

- entry.py 解析命令和选择清单。pipeline.py 读取此前实测的质量和局部质心。仅设质量 20 kg、包围盒最长边 2.25 m 两个上限。缺失实测输入的物体未入队。
- dispatch.py 负责四卡分批、显存检查、超时、拆批与断点续跑。gpu.sh 用 UUID 和设备节点将仿真实例限制到指定卡。
- capture.py 在 120 Hz 下运行。四向分别沿世界坐标系 ±X、±Y。台面静动摩擦均为 0，组合方式 max。持续在实测质心施加水平拉力，不锁转动。按实测质量和 9.81 m/s² 归一化。多碰撞部件每个物体只施一次外力，汇总其所有部件的法向接触，运动时用整体实测质心位移差分估计平动速度。
- reduce.py 单独判定每个方向和阶段。静态结果是连续粗搜和 9 次恒力二分后的起滑阈值 F/(mg)，两端各复测 3 次。动摩擦来自撤力后有效速度区间内的线性拟合。运行时材质仅用于事后对比。对照块的设定值为 0/0、0.5/0.5、0.6/0.4。第三块的起滑阈值可能显著低于设定值，不能把该阈值解释为准确标定的材料静摩擦系数。
- 每批的 channels.json 说明 NPZ 各通道和单位。items.json 记录输入和接触部件，reference.json 记录加载后的碰撞材质。results.jsonl 保留逐阶段诊断，motion.jsonl 单列特殊运动和待核查项，controls.jsonl 记录标准块。滚动、倾倒、自转、滚滑混合、接触丢失、未起滑和不确定状态均不计为程序失败。质心初始高度非正或偏离工位过远会保留原判定并标为不确定。
- aggregate.py 汇总到 reports。objects.csv 按物体给出四向结果，phases.csv 为长表，motion.csv 记录特殊运动，controls.csv 和 batches.csv 用于核查标准块，warnings.csv 为加载警告，pending.csv 记录缺失项。统计按有效方向计算均值，不补零。全量应有 4,742 件、37,936 条原生阶段记录。


## 轨迹校验和异常恢复

```bash
bash scripts/friction.sh --audit "$RUN"
# 仅在旧批次完整采集后读取材质失败时，停止该批调度后单独执行
bash scripts/friction.sh --recover "$BATCH" --gpus 0
bash scripts/friction.sh --resume "$RUN" --gpus 0 1 2 3
```

`--audit` 从当前 index.json 中取已验收的批次，再读每个 NPZ 的状态、载荷和接触计数，输出 reports/trajectory_checks.csv。possible_neighbors 以每件物体的整条包围盒对角线为保守半径，列出两物体在已记录帧内可能靠近的情况，保存最小质心距离（米）及对应片段名。这只是筛查。台面接触传感器不能确认物体之间是否碰撞，初始静置过程和相邻物理步之间的接触也无法用它排除。

`--recover` 仅适用于四向轨迹已齐全但材质读取报错的旧批次。新目录复用原始轨迹，重新加载相同物体并读取材质，验证工位一致后重新计算。新采集遇到材质缺失会单独记录 issues。objects.csv 的 reference_source 中，post_trial 表示试验结束后读取，reload 表示重载后读取，unavailable 表示没有可用值。没有用默认值补齐。summary.json 的 with_both 要求两阶段各至少有一个有效方向，same_direction_both 要求至少一个方向同时有效，all_eight 要求八条都有效。质量、质心来自先前实验，结果仅适用于此仿真协议。
