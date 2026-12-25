# F1TENTH 自动驾驶模仿学习｜近场加权与风险限速 DAgger

复现 Pure Pursuit 教师、行为克隆（BC）和 DAgger，在同标注预算下比较纯 LiDAR、赛道条件观测、近场预瞄加权，以及推理阶段的风险限速。

[完整演示文稿及逐页讲稿](ppt/f1tenth-imitation-learning.pptx) · [上游与许可](sources.md) · [新版逐回合数据](benchmarks/v2/runs.csv) · [汇总](benchmarks/v2/summary.csv) · [配对差值](benchmarks/v2/mean-delta.csv)

## 关键实测结果

每个模型使用 6,000 个专家标签、3,250 次更新。3 个训练种子在两条赛道上完成三组重置测试。**参考线版合计完赛 210/216 次，近场加权版完赛 212/216 次，加限速后完赛 216/216 次，碰撞为 0。**

| 策略 | 原测试 | 新增扰动 | 独立扰动 | 总完赛 |
| --- | ---: | ---: | ---: | ---: |
| 参考线 DAgger | 45 / 48 | 71 / 72 | 94 / 96 | 210 / 216 |
| 近场加权 DAgger | 47 / 48 | 72 / 72 | 93 / 96 | 212 / 216 |
| **近场加权 + 限速** | **48 / 48** | **72 / 72** | **96 / 96** | **216 / 216** |

独立扰动包含每条赛道 16 个重置。限速版在训练赛道的完赛次数由参考线版 **46/48 提高到 48/48**。两种方法在未见赛道均为 48/48，限速版平均圈时较参考线版缩短 **0.71 秒**。训练赛道的共同完赛回合平均慢 0.43 秒。

![三组测试中的碰撞次数与完赛结果](docs/images/highlights/results.png)

## 技术架构与场景

以 Pure Pursuit 提供转角与速度标签，学生驾驶采样、专家重标注和数据聚合构成 DAgger 闭环。47 维学生观测融合 30 束降采样 LiDAR、8 个车体坐标系二维参考点和当前车速。近场版重加权参考点的横向分量，抑制远场几何与激光量值对近期偏差的影响。推理时复用近场版模型，根据横向偏离与预测转角限制目标速度，网络输出的转角直接执行。

![近场预瞄特征与风险限速的优化架构](docs/images/highlights/architecture.png)

![原参考线策略出现碰撞的六个位置及新版配对轨迹](docs/images/highlights/scenes.png)

![仅使用近场加权时的碰撞场景](docs/images/v2/preview-failures.png)

局部轨迹图固定同一训练种子和初始位姿，橙色叉号表示原策略的碰撞位置。两条赛道均由仿真器提供定位与参考线，独立扰动组测试的是新起点及位姿扰动。

## 基线与消融

纯 LiDAR 的 BC、标准 DAgger 和归一化 DAgger 在初始对照中均未完赛。加入参考线以后，训练赛道完赛 21/24 次，未见赛道完赛 24/24 次。近场加权与推理限速的对照使用同一份近场模型参数，便于检查限速的作用。[基线汇总](benchmarks/summary.csv) · [分种子结果](benchmarks/v2/by-seed.csv) · [初始碰撞位置](docs/images/collision-detail.png)

## 复现

实测设备为装有 RTX 3050 Laptop 4 GB 的 Windows 笔记本。训练和仿真使用 Core i7-11800H CPU。上游 Gym、地图和教师固定到同一提交，适配层补齐旧版 TTC 的无碰撞返回值并在换图时刷新共享激光地图。

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt
& $py prepare.py
& $py run.py --method expert --output results/main
foreach ($seed in 0,1,2) {
    & $py run.py --seed $seed --output results/main
}
& $py analyze.py --runs results/main
& $py compare_v2.py
& $py guard.py
& $py holdout.py
& $py analyze_v2.py
& $py -m unittest discover -s tests -v
```

准备好固定版本源码后可离线复跑。已有训练权重时可用 `run.py --evaluate-only` 重放。新版汇总命令会根据新日志更新对应 CSV 与场景图。
