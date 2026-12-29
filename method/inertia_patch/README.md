# 辅助部件转动惯量补丁

需要配置 BEHAVIOR-1K 数据集和项目运行环境。只处理用户显式指定的资产。模型 ID 可以写作 类别-模型 或 类别/模型，不需要提前登记。没有默认资产集或占比筛选。

## 保存修改后的加密 USD

```bash
cd ~/experiment
method/inertia_patch/run.sh mug-ppzttc beaker-effbnc
```

终端显示输出目录 runs/inertia_patch_时间戳_随机串/。objects/<类别>/<模型>/usd/ 中只有改动过的加密 USD；材质和其他文件沿用源数据集。report.json 记录每个模型修改的字段路径、旧值和统一目标值。空字典表示跳过。导出不会改变下次仿真默认加载的资产。

## 仅在一次运行内使用

```bash
source ~/experiment/activate.sh
~/experiment/method/inertia_patch/run.sh mug-ppzttc beaker-effbnc -- python your_experiment.py
```

把 -- 后的命令替换成实际仿真程序。补丁在加载场景前生成，bwrap 将修改版文件临时挂载到原数据集的对应路径。进程退出后清理临时 USD，保留报告。可用环境变量 B1K_INERTIA_PATCH 获取报告路径。已启动的其他仿真不受影响。自行覆盖数据目录的启动器可能遮蔽补丁。

## 批量输入

```bash
~/experiment/method/inertia_patch/run.sh --file assets.txt
~/experiment/method/inertia_patch/run.sh --file assets.txt -- python your_experiment.py
```

assets.txt 每行一个或多个 ID，空白分隔，支持 # 注释。重复 ID 自动合并。空输入、未知模型会终止，不启动实验。兼容原来的 --only 单资产语法。

## 匹配规则

只处理名字以 meta__ 开头、具有 PhysicsMassAPI 且显式设置静态 physics:diagonalInertia 的辅助部件。三轴均为有限值且最大分量大于 1e-9 kg·m² 时，统一改成每轴 1e-10 kg·m²。未匹配则跳过。不写回原始数据集。该近零值用于对照实验，不能视为真实标定值。
