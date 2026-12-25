# 实现与数据来源

- [宾夕法尼亚大学 mLAB 的 F1TENTH Imitation Learning](https://github.com/mlab-upenn/f1tenth_il/tree/1852432f56db6a7cb8419b3196b6656bc8b92820)，固定到提交 `1852432f56db6a7cb8419b3196b6656bc8b92820`。
- [上游许可证](https://github.com/mlab-upenn/f1tenth_il/blob/1852432f56db6a7cb8419b3196b6656bc8b92820/LICENSE) 为 MIT。实验导入上游 F1TENTH Gym、地图、竞速线、Pure Pursuit 教师与双隐藏层 MLP。上游源码由 `prepare.py` 下载到忽略目录。
- [A Benchmark Comparison of Imitation Learning-based Control Policies for Autonomous Racing](https://arxiv.org/abs/2209.15073)。本项目沿用其学习框架，自行定义配对重置、标注预算和归一化优化实验。

本项目的教师示范及测试轨迹来自本机仿真。
