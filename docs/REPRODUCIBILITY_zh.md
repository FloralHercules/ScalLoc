# 论文复现入口

本次复现代码对应 `paper-repro-20261213` 标签。英文完整说明见
[reproduction/README.md](../reproduction/README.md)。记录 `git rev-parse HEAD`
即可确定使用的代码版本；各子目录保留了原始脚本哈希与移植说明。

## 先在 CPU 上重建表格和图

在仓库根目录运行：

```bash
python -m pip install -r reproduction/requirements-analysis.txt
python reproduction/verify_release.py
python reproduction/reproduce.py all
```

默认使用随仓库提供的小型数值记录，生成表格、轨迹级 bootstrap 置信区间和
不依赖地图的当前数值图，输出到 `outputs/reproduction/`。其中逐帧中位数和
分位数保留为已审计的结果快照，不能从逐轨迹均值重新得到；独立逐帧复算请使用
[statistics](../reproduction/statistics/README.md) 中的原始结果入口。

卫星轨迹图需要已公开资源包中的地图：

```bash
python reproduction/reproduce.py all --reference-map data/maps/changsha/ref.tif
```

## 重新运行实验

- [完整阈值、冻结源程序与运行环境配置](../reproduction/runtime/README.md)
- [Planar-H、Full 参考及去起伏实现](../reproduction/planar/README.md)
- [12 条序列 × 18 条件的鲁棒性实验及聚合](../reproduction/robustness/README.md)
- [对比方法、上游源码准备、缓存和依赖检查](../reproduction/baselines/README.md)
- [绘图脚本、图表输入及人工排版边界](../reproduction/figures/README.md)

基线依赖可能需要各自的 CUDA/C++ 环境，不宜将不同上游 requirements 强行混装。
源码、地图、权重不足时预检查会明确失败，不会用占位结果代替计算。

## 与论文／回复保持一致

公开主程序命令是 `python run.py --config configs/default.yaml`，依赖文件是
`requirements.txt`，权重目录是 `weights/vggt`、`weights/minima`、`weights/dinov2`。
旧附录的 `ScalLoc1.py`、`requirements_runtime.txt` 及旧权重路径指向研究目录，
不能直接作为公开版安装说明。返修实验采用本目录另行冻结的程序与明确入口。

全部 216 条用于主评估，没有 27/189 调参划分。最终鲁棒性是 12×18，
旧 24 条方案已被替代；12 条子集不是地理留出，也不是主实验前预注册。
去起伏实验仅完成 38/216，不作为完整实验结果；脚本可供显式重新运行。
延迟是计算耗时驱动的离线重放，并非机载在线实测。

本次代码整理实际进行了 CPU 数值检查、原始统计复算和绘图验证；没有重新运行
全部 GPU 推理。环境快照、上游提交缺失及部分人工图源未保留的情况均已记录，
不能因代码公开而声称这些证据已补齐。
