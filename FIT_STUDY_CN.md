# 固定基线 fast-v1

依据服务器六案例 `occ_cuda_speed_20261231_182549` 的真实结果，将 `fused_cuda_combined200` 固定为 fast-v1；后续均和此组对照，不再在该名称下修改计算或损失配置。

```bash
cd ~/projects/OccTetHeart
git pull --ff-only origin codex/occtetheart-clean
CUDA_VISIBLE_DEVICES=0 bash scripts/run_cuda_occupancy.sh fast
# --cases tube torus 可先跑子集；--case-dir 可加真实稠密案例
# 重跑大网格实验时保留相同 --case-dir、seed 和快照选项。
```

|选项|fast-v1 固定值|结论|
|---|---|---|
|占据后端|cuda_fused，prob_union，FP32|微基准明显降低反向耗时和显存，端到端也有效|
|投影后端|cuda，最近三角形点到平面，权重 .1，全程|当前约 .79 ms/步；原 CPU 约 17 ms/步，保留|
|候选区域|AABB 扩展 0，tile 6³，16384 对/批，上限 4194304 pair-voxels|历史小例明显加速；最佳 tile 大小依网格/体素比而定|
|全域目标|活动块精确汇总全图 Dice/L1，权重 1/.5|包含误占与漏占，不人为裁掉背景；不改变目标，收益随活跃比例变化|
|形变|NVP 六层、128 维形变码冻结、参考 xyz 冻结；关闭全局变换；每100步 rebase|与受控实验一致，不把关闭自由度算作等价算子加速|
|调度|200步；LR .001→.0002 后半余弦；alpha 16/32/100，bias .05/.025/.005|收敛权衡，不是通用速度优化|
|质量|0.05/0.2/1；体积比对数屏障 .001、起点 .2；表面 .001|模型设置，非性能优化，也不保证无翻转|
|记录|seed=42，每50步导出，逐步记录体积和损失；脚本采样间隔5|便于公平复现；实际求解可设 --snapshot-every 0，但须单独报告耗时|

真实案例使用 `bash scripts/run_cuda_occupancy.sh fast-fit --mesh ... --mesh-space local --label-nifti ... --label-value ...`；等价于 `python -m occtetheart fit --preset fast-v1 ...`。默认输出至 ROOT/outputs/fast_v1/时间戳，显式参数可覆盖 preset。改变步数时默认投影全程；改变初始 LR 时默认尾部 LR=.2倍。摘要的 preset 记录所用基础预设，cfg_args 保存实际参数；覆盖任意比较条件后不可声称是原样 fast-v1。旧入口不改默认值。

服务器实测（六例均200步；迭代率=总步数/总优化时间，含 rebase/捕获）：

|后端|Dice|RR05|MR05|s/例|it/s|峰值 MB 均值|
|---|---:|---:|---:|---:|---:|---:|
|fused|.9591|.3226|.4358|10.99|18.20|98.22|
|tile|.9574|.3008|.4203|11.65|17.17|98.21|
|graph|.9482|.3087|.4244|16.07|12.45|140.93|
|both|.9493|.3189|.4358|15.85|12.62|140.91|

四组最终均无负/零体积。Graph 确实降低典型 NVP 前向与反向时间，但两次捕获平均消耗 4.39 秒（约每步22ms），未在200步情境回本。Tile 目前仅在部分案例略快。两者保留为可选后端，不进入固定基线。独立微基准中的 cuda_prod 和 batched 没有明显差异。

**下一轮只改变一项**：先降低同步/记录开销，再考虑候选索引与半空间梯度归约；NVP 约21.13 ms/步（前向9.88 + 反向11.25），占据前向5.29 ms、几何损失到顶点反向11.61 ms（含全部正则和投影），日志/rebase采样6.01 ms。采样并非严格相加的整段 wall time。另有异常长的 Adam、占据和反向采样，可能受设备/主机负载影响，尚无证据归因。放大规模时分别改变顶点/四面体数量与体素采样分辨率，记录候选对、有效块及 peak_MB；在共享输入上比较 CUDA 后端，并分开报告捕获时间与稳定步耗时。每个优化需先通过数值/梯度检查，再用相同 seed、完整几何 Dice、质量、非法单元及真实优化总时评估；必要时重复种子，不能只依据单次 Dice。

---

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

## 官方方法统一对照（fast-v1 + 8³ 分块）

```bash
cd ~/projects/OccTetHeart
git pull --ff-only origin codex/occtetheart-clean
CUDA_VISIBLE_DEVICES=0 bash scripts/run_fourway_comparison.sh
# 使用已有案例和已完成的体网格结果（旧 GHD/DOPH 不复用）：
# CUDA_VISIBLE_DEVICES=0 bash scripts/run_fourway_comparison.sh --cases-root "$OLD/cases" --reuse-volume-from "$OLD"
# 中断恢复：OUT=/原结果目录 加 --resume，保持其他参数一致。
```

六个既有稠密案例、相同输入四面体网格/外表面和目标体素。OccTetHeart 保持 fast-v1 的网络与损失配置、8³ 分块、200 步，显式关闭全局形变，仅更新 NVP；初始学习率恢复至0.001，后半程余弦下降至0.0002。对照入口设 --rebase-every 200，训练末步不会执行 rebase，因此全程不重置 NVP 或 Adam 状态；原始 fast-v1 预设不变。VVF 官方求解器外层上限50，允许提前停止。GHDHeart 直接调用固定版本的官方 `GHD_Cardiac.fitting2target`，本轮200步（官方示例500步），其余保持 `Demo/example.py` 的36基、AdamW 0.005、每100步衰减0.8、原始距离加权Dice/拉普拉斯/厚度损失（1/0.001/0.001）；原生每步2000正点、6000负点（不足则用已有点），负点来自前景包围盒扩展0.05。合成形状无心脏解剖标志，保留公共输入坐标以及官方CPD配准，省去心脏专用解剖初始坐标系构建；不改变形变/损失/采样算法。GHD 的厚度阈值仍用原始尺度（0.01单位/mm）。[GHD 官方示例](https://github.com/Luo-Yihao/GHDHeart/blob/f150dbd6fedbdedce656be2012f784870b41c2ce/Demo/example.py)。[DOPH 官方仓库](https://github.com/Luo-Yihao/DOPH/blob/6f86203981aa26c8c5d418eaf7aea36dccb3c23d/README.md)仅公开稀疏体素化/重网格化，形变拟合指向GHDHeart，因此不再构造一个独立的DOPH拟合对照。

- 统一用原体素中心、同一绕数阈值0.5计算Dice、FP、FN；仅体网格报告RR/MR/翻转。GHD输出表面，不人为生成体网格。
- 输出 `ROOT/outputs/official_tile8_v3_norebase_时间戳`，summary.csv、aggregate.csv、trajectory.csv、failures.csv。每例 `runs/案例/方法/` 保存 final.obj、pred_mask_geometric.nii.gz、optimization.mp4、trajectory/；体网格方法另外保存MSH。GHD记录官方每10步的实际状态、最终状态及独立 registered.obj；OccTetHeart 默认每5步，VVF保留每个实际外层迭代。comparison.mp4 为三方法并列展示，非等时播放。
- GHD独立记录 basis_sec、registration_sec、optimizer_sec、fit_sec（前三项之和）、process_sec；其他方法保持原计时。过程耗时不包括视频编码。aggregate.csv 同时汇总 mean_fit_sec（GHD含基函数构建、CPD与优化）及 mean_process_sec（全进程，不含视频）。复用前校验输入、目标和连接关系，并且只复用相同学习率、迭代上限和 rebase 配置的体网格结果。若依赖缺失，按已有setup脚本补齐。

- `runs/案例/occtetheart/nvp_motion.csv` 从真实保存的网格计算顶点均值位移(mm)、相对于初始包围盒对角线的位移、去除平均位移后的 RMS 局部形变(mm)，不额外增加训练 GPU 同步。默认包含第1步，后续每5步记录。GHD 的50步轨迹为同一 GHD 求解器的中间状态，并不是独立 DOPH 结果。

## 无 Rebase：投影、分块、采样与稀疏切片

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_efficiency_sparse.sh --group dense
CUDA_VISIBLE_DEVICES=0 bash scripts/run_efficiency_sparse.sh --group sparse
# 全部一并运行：--group all；可用 --cases tube torus thin_tube 筛案例。
# 用 --cases-root /已有官方对照目录/cases 重用完全相同的源网格和体素。
# 相同 OUT 和参数追加 --resume；默认保存轨迹，追加 --videos 生成视频。
```

全部200步、仅NVP、LR .001→.0002、无rebase，原 fast-v1 不变。稠密：tile8/tile6/tile4（仅改变分块），proj02/proj04（6³、投影权重.2/.4，对照tile6的.1），sample50/sample25（6³、投影.1、每步分层选50%/25%有前景和纯背景空间块，保留每个所选块全部候选四面体；按实际入样概率加权Dice求和项与L1，Dice比值并非无偏）。块筛选在候选对展开后、排序和占据 CUDA 之前，节省占据前后向、不能省掉全网格形变或候选生成。

稀疏：dense_occ、sparse3、sparse5 分块均1×6×6、投影关闭（防止MC在切片间生成虚假表面），后两组只每隔3/5个Z采样真实平面，包括已观测的空白平面。完整目标保留作测试，训练仅使用另存的观测NIfTI及 `--observed-z`；未观测体素既不作为背景也不参与Dice/L1，有效L1分母为观测体素数。最终输出完整体网格和预测，报告全体积、观测面、未观测面三种绕数Dice。不能用原稠密投影直接处理稀疏切片。

结果目录 `$ROOT/outputs/efficiency_sparse_时间戳`；summary.csv、aggregate.csv、trajectory.csv、failures.csv，另存每组完整参数、最终MSH/OBJ、占据NIfTI及真实迭代网格。trajectory.csv 记录实际保存状态的累计训练耗时与几何Dice；几何评估和视频不计入训练时长。对同组选择最快、且精度/质量持平的配置，不预设随机采样一定更快。
