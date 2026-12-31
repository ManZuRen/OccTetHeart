# 200 步受控对照

在仓库根目录激活现有环境后运行。输出默认位于 /mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart/outputs/occupancy_bench_时间戳，ROOT 可覆盖项目输出根。使用已有体素标注的规则网格，所有输入网格必须正向。未标注切片不能填零当成背景。

```bash
CUDA_VISIBLE_DEVICES=0 OCC_SAMPLE_EVERY=5 python -m occtetheart.benchmark_occupancy --study projection_occ --cases tube thin_tube torus ellipsoid
```

省略 --cases 跑原六例。--study occupancy 只做纯占据。可加 --arms base200 packed200 选择子集。普通 --methods 保持原语义。所有组都只训练 NVP，种子 42，初始 LR 0.001，每 100 步 rebase（最后一步不重置），6³ 分块、16384 对/批、AABB 扩展 0、prob_union。Dice/L1 权重 1/0.5，联合组全程表面投影 0.1。Alpha 16/32/100、bias 0.05/0.025/0.005、质量权重 0.05/0.2/1 在 300 步的 100/200 或 200 步的 67/133 后切换。

|组|参照|变化|
|---|---|---|
|base300|历史基线|重新计时，保留第 200 步网格|
|base200|base300|缩短训练，阶段按比例压缩，只 rebase 一次|
|packed200|base200|--active-block-loss，按活动块精确汇总全图目标|
|roi200|packed200|--l1-union-margin 2，仅更改 L1 固定分母|
|barrier200|packed200|--flip-mode log --flip-start .2 --lambda_relu_tet .001，替换原负体积项|
|lr200|packed200|--nvp-tail-lr .0002，前 100 步保持 .001，之后余弦下降|
|combined200|barrier200|再打开 lr200 调度，仍用全图分母|

- 活动块沿用每步四面体包围盒分配和原始分块原点。只处理有候选的块，用 GT 总前景补足未触及的前景。边缘填充无贡献。省去训练时整幅预测图的写入和归约，不减少半空间查询次数。浮点求和顺序会改变。初始化和导出仍计算全图。仅支持 batched、full 和无需稠密预测图的投影。
- roi200 的分母为初始网格与目标前景联合包围盒向各轴外扩 2 个采样间隔、裁到图像内后的体素数。分子包含全图误差，包括框外误占据。分母不随形变变化，相比原始 L1 强度乘以全图体素数/框内体素数。
- 令 x=(V/V初始)/0.2。x≥1 无惩罚，0.01≤x<1 使用 -(1-x)² log(x)，更小处接切线，负体积仍有恢复梯度。所有单元惩罚取 L2 范数后乘 .001。参考体积跨 rebase 固定。借鉴 IPC 的截断对数形式，改用体积比、切线延拓及 L2 汇总属于本项目实验设计。很多单元同时压缩会增强惩罚，不保证不翻转。单独调用 fit 时需显式设置 --lambda_relu_tet .001 并关闭全局变换。
- summary.csv 看全域 winding_dice、RR05、MR05、neg、zero、fp/fn、首次非法步 first_invalid_step（空表示未检测到）、优化时间及 ms_per_step。pre_step_peak_neg 是更新前峰值，最后一步另看 neg。trajectory.csv 对比 base300 的第 200 步和 base200 终点。aggregate.csv 只汇总各组均成功的案例。失败看 failures.csv。每例 commands.json 保存完整参数。不要把出现翻转的高 Dice 当作可用结果。

参考 [GHDHeart 示例](https://github.com/Luo-Yihao/GHDHeart/blob/main/Demo/example.py)、[DOPH 稀疏提取](https://github.com/Luo-Yihao/DOPH/blob/main/doph_sparse_pipeline.py)、[IPC 障碍函数](https://phys-sim-book.github.io/boundary-treatments/distance-barrier-for-nonpenetration/dist_barrier_formulation.html)。

## CUDA 最近三角形投影

沿用同一个 marching cubes 目标和面心最近三角形、点到平面损失。CUDA 后端仅替换每步 CPU KDTree/NumPy 最近点查询，目标 AABB 树在初始化时建立，以 warp 并行查询，使用 FP64 几何计算。最终损失和 autograd 保持原实现。默认仍为 CPU，单独 fit 加 `--projection-backend cuda` 且开启 surface projection 即可。首次调用会编译 PyTorch CUDA 扩展（需要已有 CUDA 12.4、C++ 编译器、ninja；无额外 Python 包）。

```bash
cd ~/projects/OccTetHeart
git pull --ff-only origin codex/occtetheart-clean
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export ROOT=/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart
export TORCH_EXTENSIONS_DIR="$ROOT/torch_extensions"
mkdir -p "$TORCH_EXTENSIONS_DIR"
export MAX_JOBS=4 CUDA_VISIBLE_DEVICES=0 OCC_SAMPLE_EVERY=5
python -m tests.test_cuda_projection
OUT="$ROOT/outputs/projection_cuda_$(date +%Y%m%d_%H%M%S)"
python -m occtetheart.benchmark_occupancy --study projection_occ --arms combined200 cuda_combined200 --out "$OUT"
```

上面的两组只改变投影后端。单测输出六个案例的面心最近点、法向和顶点梯度一致性校验以及预热后的投影前向 wall-clock 中位耗时。训练比较看 summary.csv 的 projection_ms、ms_per_step、optimizer_sec、winding_dice、RR05、MR05、neg。

可用 `--arms cuda_base300 cuda_base200 cuda_packed200 cuda_roi200 cuda_barrier200 cuda_lr200 cuda_combined200` 对照 CUDA 下的分项改动，也可以混合 CPU 与 CUDA 组，例如 packed200 cuda_packed200。普通 `--methods projection projection_occ occupancy vvf --projection-backend cuda` 仅改变前两个方法的投影后端。默认已有六个形状；`--case-dir` 可重复加入真实案例（仅稠密监督），`--seed` 可改变随机种子。若中断，使用相同命令、同一 OUT 并追加 `--resume`，已完成且保存了 benchmark_done.json 的组会跳过，未完成的组从初始网格重跑，保留旧目录。

## 占据 CUDA 对照

激活现有环境，在仓库根目录执行。脚本默认使用 /usr/local/cuda-12.4，可用 OCC_CUDA_HOME 覆盖。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_cuda_occupancy.sh check
CUDA_VISIBLE_DEVICES=0 bash scripts/run_cuda_occupancy.sh joint
CUDA_VISIBLE_DEVICES=0 bash scripts/run_cuda_occupancy.sh pure
```

- check 编译并核对饱和、多个零因子、跨批、边界块、顶点梯度。六例初始网格用 alpha=16/32/100 检查，计时固定 alpha=100，预热 3 次、10 次取中位数。微基准记录在输出目录旁的 *.micro.*.csv。前向含候选生成及渲染，反向到顶点，不含 NVP 或损失。
- joint 自动先执行占据和投影测试，再固定 CUDA 投影、比较三种占据实现。pure 自动先做占据测试，拟合仅使用占据和原正则。cpu-projection 固定原 CPU 投影。训练默认六例，可追加 --cases tube torus。中断后指定 OUT=原目录，命令末尾追加 --resume。
- 组名前缀 prod_ 仅替换批内分段乘积及反向。fused_ 再融合四面归一化距离、sigmoid 和乘积，反向重算并按块与四面体的配对归约梯度。配对排序、半空间参数构造、跨批合并、顶点梯度汇总及 NVP 仍用原路径。cuda_ 指投影，fused_cuda_combined200 表示两者都开。
- 单独 fit 使用 --occupancy-backend cuda_prod 或 cuda_fused，限 FP32、固定体素间距、prob_union、无额外 opacity、一阶求导。默认 batched。summary.csv 的 backward_ms 是整个训练反向，peak_MB 是进程训练峰值。看整步 ms_per_step、winding_dice、RR05、MR05、翻转和首次非法步，浮点舍入可能改变优化轨迹。

## 第二轮速度对照

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_cuda_occupancy.sh speed
```

可追加 `--cases tube torus`。用 speed-pure 切换到纯占据。先检查同一几何上的占据、顶点梯度及 NVP 参数梯度。预检失败时停止并记录错误。仅显式设 OCC_GRAPH=0 才执行两组。已有两组时运行 `CUDA_VISIBLE_DEVICES=0 bash scripts/run_cuda_occupancy.sh complete` 补齐最近一次标准 speed 目录，也可在 complete 后指定原输出目录。补跑读取原协议和案例，按 benchmark_done.json 跳过已完成组，保留旧汇总备份。图检查日志保存在原目录 graph_preflight_*.log。

|组名前缀|占据|NVP|
|---|---|---|
|fused_|上一轮融合版|常规执行|
|tile_|共享内存、候选并行和索引复用|常规执行|
|graph_|上一轮融合版|CUDA Graph|
|both_|同 tile_|CUDA Graph|

四组使用相同 combined200 配置。joint 对应的 speed 使用 CUDA 投影。单独 fit 选择 `--occupancy-backend cuda_tile` 和可选的 `--graph-nvp`。每个线程块处理 32 个采样点，4 个 warp 共享每批最多 16 个四面体面参数，按原顺序相乘。活动块路径为域外单元分配零个候选，省去 nonzero 同步，不返回 selected_indices。每步重新生成候选，反向复用所属块索引。graph 和 both 采用分段 CUDA Graph。每层的 Tiny-CUDA-NN DenseGrid 在图外执行，图中仅含 PyTorch 特征投影、MLP、坐标更新及其反向。编码器保持可训练，重置网络后重新捕获。导出仍走原模型。训练摘要 graph_scope 为 torch_coupling_tails，不能与整网捕获混称。

summary.csv 的 it_s、ms_per_step 包含重捕获和日志，capture_sec 为整次训练累计捕获时间。loss_to_vertices_ms 包含占据、投影及正则反向到顶点，nvp_backward_ms 为顶点到参数的反向，两者之和为 backward_ms。采样计时只用于定位开销。用相同案例比较整步耗时、winding_dice、RR05、MR05、neg 和 first_invalid_step。
