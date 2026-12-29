# Versatile Volume Fitting 对照（2026）

## 原理与公平性

官方实现：[fprotais/Mesh_optimization](https://github.com/fprotais/Mesh_optimization)，固定源码版本 `010e04ff10478e25e1e5c85713f6061bbe69cd29`。使用原始 `geogram_smooth.cpp`，不改变质量能量、切平面查询、内部顶点优化或默认 100 次迭代上限。CPU/OpenMP；无需 CUDA、PyTorch3D 或新建 Python 环境。

本适配：同一 NIfTI 前景标签 → Marching Cubes 0.5 等值面（不平滑、不配准、边缘补零、保留各向异性间距）→ 官方体网格优化 → 原始 NIfTI 网格上的几何占据评估。只使用源网格和目标标签，不读取合成案例的 `target_local.msh`。保留顶点编号及四面体连接关系；检查输入/输出网格；混合初始方向直接报错，而非通过改索引隐藏翻转。当前为单一二值占据任务，导出的评估 MSH 不传递多材料标签。

注意：官方优化目标是曲面切平面距离 + 单元质量，而非 Dice/L1。稀疏/未知切片不可直接当背景；这个适配仅对完整三维二值分割公平。官方还可接入 SDF oracle，但此版本不重写其求解器。边界碰到图像边缘时补零会人为闭合目标，应按任务核查。有负体积单元时，统一的边界绕数 Dice 不代表网格单元并集的可靠几何度量，必须同时看质量。

## 安装与运行

在当前 OccTetHeart 环境中执行（SSL 校验默认开启，有服务器证书问题才指定 INSECURE_SSL=1；仅作用于本命令）：

```bash
INSECURE_SSL=1 BUILD_JOBS=8 bash scripts/setup_volume_baseline.sh
```

仅运行 VVF（默认生成同一个 tube 合成案例）：

```bash
OMP_THREADS=8 bash scripts/run_volume_comparison.sh
```

与已有 OccTetHeart 实验统一评估（初始网格和标签须相同）：

```bash
CASE_DIR=/实际路径/tube_case \
COMPARE_RUN=/实际路径/fit/20261229_xxxxxx \
EVAL_DEVICE=cuda:0 OMP_THREADS=8 \
bash scripts/run_volume_comparison.sh
```

若要同时运行我们的方法，从同一个 source 开始：

```bash
CUDA_VISIBLE_DEVICES=0 RUN_OURS=1 ITERATIONS=300 EVAL_DEVICE=cuda:0 \
bash scripts/run_volume_comparison.sh
```

实际数据：

```bash
python -m occtetheart volume-baseline \
  --mesh /path/to/aligned.msh --mesh-space local \
  --label-nifti /path/to/target.nii.gz --label-value 2 \
  --target-rescale .01 --threads 8 --device cuda:0 \
  --output-dir /mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart/outputs/vvf_acdc
```

`--mesh-space` 支持 local/world-mm/voxel/image-mm/centered-direction，必须使用真实坐标约定；仅准备转换文件可加 `--prepare-only`。

## 输出

默认保存在 `/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart/outputs/vvf_<时间>/vvf/`：

- source.mesh、target.obj：实际交给官方方法的输入（统一局部坐标）。
- output.mesh、tetra_final_soft_volume_rebase.msh：官方结果及换格式后的体网格。
- pred_mask_final.nii.gz、gt_mask.nii.gz：同一原始网格空间的二值体素。
- comparison.json：统一几何 Dice、FP/FN、MR/RR、负体积、耗时（VVF 含官方输入输出，OccTetHeart 用已记录训练时间）。
- solver.log：实际官方迭代记录。
- visualization/scene.html：可拖动三维场景（初始/最终网格、目标和预测占据）；final.obj 为世界坐标曲面。
- 当前官方 CLI 只保存初始及最终网格，不伪造逐步优化视频。

## 本地端到端验证

原弯管案例（336 顶点、1152 四面体、37×37×35 体素），官方 100 次迭代、8 OpenMP 线程：
Dice 0.78415 → 0.96620；MR p05 0.54278 → 0.29330；RR p05 0.54500 → 0.12478；RR<0.2 单元 0 → 102；负体积 0 → 0。连接关系完全相同。求解器进程耗时约 40.04 s（含其 I/O，不含几何评估）；实际耗时需在服务器重新测量。日志中多次出现线搜索达到上限，未宣称求解器严格收敛。当前只验证 VVF，没有在本地 CPU 重跑 GPU NVP 拟合。
