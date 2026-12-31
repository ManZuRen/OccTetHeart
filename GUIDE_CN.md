# OccTetHeart：部署、坐标与拟合

新实验统一在仓库根目录用 `python -m occtetheart <命令>`。旧实验入口保留，避免破坏历史结果。无需 MRI 强度图或分割网络：输入为线性四面体网格和目标三维标签 NIfTI。

## 1. 环境和最小实验

已有环境直接激活，不要重复安装。新环境可用 CUDA 12.4 + PyTorch 2.5.1：

```bash
cd ~/projects/OccTetHeart
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export ROOT=/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart
mkdir -p "$ROOT"/{data,templates,prepared,outputs}
# 仅全新环境：CUDA_HOME=$CUDA_HOME OCC_TEST_OUTPUT_DIR="$ROOT/outputs/smoke" bash scripts/setup.sh
# source .venv/bin/activate
python -c 'import torch,tinycudann; print(torch.__version__,torch.version.cuda,torch.cuda.is_available())'
python -m occtetheart --help

# 不需要真实数据。新目录必须不存在；可以多次运行，结果不覆盖。
D="$ROOT/outputs/demo_$(date +%Y%m%d_%H%M%S)"
CUDA_VISIBLE_DEVICES=0 python -m occtetheart demo --output-root "$D" --fit --iterations 100
# 仅生成数据（无 GPU）：去掉 --fit，可使用相同的后续 prepare/render/dice 命令
```

合成实验默认使用 `--case tube`：336 个顶点、1152 个四面体、贯通内腔，具有弯曲、扭转、截面变化和局部隆起；默认开启全局变换，不做 ICP，同时优化整体与局部形变。原始简单盒子用 `--case box`（48 个四面体、27 个顶点，仅整体缩放加平移，默认开启全局变换）。两种案例的目标均为二值体素（标签 1），NIfTI 带非零物理原点、旋转与反射方向。输出 `source_local.msh`、`source_world.msh`、`target_local.msh`、`target.nii.gz` 及拟合目录 `fit/`。

## 2. 坐标契约：不要混淆坐标变换与配准

设 NIfTI 仿射矩阵 A = [B,t]，体素索引 i=(x,y,z)，spacing s=列范数(B)，方向 D=B diag(1/s)，中心 c=(shape-1)/2，统一尺度 k=0.01（mm → dm）。拟合坐标为 **p=k·s⊙(i-c)**。真实物理坐标为 w=A·[i,1]，因此 w=D·p/k+A·[c,1] 的前三维。张量始终 ZYX；顶点、spacing、affine 始终 XYZ。

| mesh-space | 含义 | 使用场景 |
|---|---|---|
| local | 中心化、缩放、沿体素轴 | 新配准输出、拟合最终网格 |
| world-mm | NIfTI affine 定义的真实物理坐标（RAS+ mm） | 与 MRI 同坐标的网格 |
| voxel | NIfTI 连续 voxel index，0-based | 体素网格抽取方法输出 |
| image-mm | 体素轴正向 mm，原点为首个体素中心 | 旧 Iso2Mesh 等输出；确认来源 |
| centered-direction | 已中心化且缩放，再乘 NIfTI 方向矩阵 | 历史注册输出（兼容旧默认） |

`--mesh-is-local` 等价于 `--mesh-space local`。历史脚本未显式指定时仍按 centered-direction 处理，新命令应始终明确 mesh-space。非正交/剪切 affine 拒绝输入（先重采样）；非 mm 单位拒绝，未注明则假设 mm。发生坐标反射时统一交换局部单元的前两顶点，保持单元原有有向体积符号；不会擅自修复已存在的翻转。拟合不改变单元连接、数量、顺序；输出保留四面体 cell data（如 Gmsh physical tags）和点数据，不保留额外表面单元或原始 Gmsh 数值 ID。

## 3. 数据准备与配准：两个互斥路径

**已有对齐网格**：只作坐标变换，不改变形状（也可直接给 fit 的 mesh-space 参数）。

```bash
LABEL="$D/target.nii.gz"
python -m occtetheart prepare --mesh "$D/source_world.msh" --label-nifti "$LABEL" \
    --from-space world-mm --to-space local --output "$D/converted.msh"
```

**独立模板**：先粗尺度估计，再 PCA 轴排列/正旋转搜索 + trimmed similarity ICP；目标使用指定标签边界点，源使用四面体外边界的面积加权采样。新 prepare 输出 local；只做均匀缩放、旋转、平移，不形变内部。

```bash
python -m occtetheart prepare --mesh "$D/source_local.msh" --label-nifti "$LABEL" \
    --register --labels 1 --template-scale auto --output "$D/aligned.msh"
# --template-scale 0.01：已知模板为 mm；1：已知模板为拟合单位
# --scale-min 0.35 --scale-max 2.5：在预缩放之后约束 ICP 倍率
# --seed 42 --trim 0.88 --maxiter 120；稀疏切片可选 --z-constraint（local Z）
```

自动预缩放只是边界 RMS 尺寸比，不保证解剖对应；检查配准 JSON 的 mean_nn、p90_nn、缩放和 bbox，并用 dice/可视化验证。配准可使用多个标签，如 `--labels 2 3`；拟合监督仍是独立的 `--label-value`（-1 表示所有正值）。不要给独立模板同时使用 from-space，不要重复减中心或乘 0.01。JSON 保存变换矩阵/尺度/目标坐标，重新生成配准需新输出路径。

## 4. 拟合和评价

**稠密标签推荐固定基线 fast-v1（200 步）**：六案例实测最快的 fused_cuda_combined200。只优化 NVP，CUDA 占据与 CUDA 表面投影、活动块全域损失；禁用 Tile/Graph。旧 fit 的默认配置不变。

```bash
# 六例基线复现（同一配置、同一评价；不重复跑 CUDA/Graph 微基准）
CUDA_VISIBLE_DEVICES=0 bash scripts/run_cuda_occupancy.sh fast

# 已对齐的真实案例：显式指定坐标、标签和输出路径
CUDA_VISIBLE_DEVICES=0 bash scripts/run_cuda_occupancy.sh fast-fit \
    --mesh "$D/aligned.msh" --mesh-space local \
    --label-nifti "$LABEL" --label-value 1 --target-rescale 0.01 \
    --model-path "$ROOT/outputs/fast_v1_patient"
# 等价入口：已配置 CUDA_HOME/TORCH_EXTENSIONS_DIR 时 python -m occtetheart fit --preset fast-v1 ...
# --snapshot-every 0 可关闭中间网格导出；严格复现六例时保留默认 50。
```

完整参数、实际计时及后续优化判据见 [FIT_STUDY_CN.md](FIT_STUDY_CN.md#固定基线-fast-v1)。fast-v1 只适用于稠密标注；稀疏 MRI 的未观测区域不能当作背景，不能直接使用该配置中的全域占据及由稠密标签提取的表面投影。

**原始自定义入口**（用于其他配置、稀疏监督研究或历史实验）：

```bash
python -m occtetheart fit --mesh "$D/aligned.msh" --mesh-space local \
    --label-nifti "$LABEL" --label-value 1 --target-rescale 0.01 \
    --model-path "$D/fit_registered" --iterations 100 --rebase-every 50 \
    --deformation-mode nvp --render-mode prob_union --adaptive-support \
    --loss-roi-z-mode union --save-final-volume

python -m occtetheart render --mesh "$D/aligned.msh" --mesh-space local \
    --gt-nifti "$LABEL" --label-value 1 --physical-scale 0.01 \
    --mode prob_union --alpha 500 --halfspace-bias 0.005 --binary-thresh 0.7 \
    --adaptive-support --render-full-volume --output-dir "$D/render"

# 找到最新实验（训练输出默认有时间戳，实际路径在 [ok] output_dir 中）
RUN=$(find "$D/fit_registered" -name training_summary.json -printf '%h\n' | sort | tail -1)
python -m occtetheart quality --mesh "$RUN/tetra_final_soft_volume_rebase.msh"
python -m occtetheart dice --mesh "$RUN/tetra_final_world.msh" --mesh-space world-mm \
    --label-nifti "$LABEL" --label-value 1 --target-rescale 0.01 --output-dir "$RUN/geometric_dice"
```

| 参数/输出 | 作用 |
|---|---|
| deformation-mode nvp（新 fit 默认） | 固定参考顶点、形变编码及其他非 NVP 参数，优化 NVP 网络与独立全局变换；显式 --no-optimize-global-transform 可仅优化 NVP；记录 NVP 梯度 |
| vertex / hybrid | 关闭 NVP、直接优化点 / 同时优化点和 NVP；旧脚本的默认保持 vertex |
| alpha / alpha-final, halfspace-bias / halfspace-bias-final | 占据过渡和偏置调度，可通过 sharpness-start-fraction 指定初始保持比例 |
| render-mode、block-size Z Y X、tetra-chunk-size | 聚合、分块、显存控制；adaptive-support 以单元阈值扩充候选范围，非精确截断 |
| loss-roi-z-mode | 完整标注可用 full（全 NIfTI 域）或 union（并集包围盒裁剪）；稀疏切片用 gt_nonempty_slices（不能处理任意缺失切片） |
| rebase-every | 将当前形变写入参考顶点、重置网络；连接关系不变 |
| lambda-volume-dice / lambda-volume-l1 / lambda_quality / lambda_relu_tet / lambda_surface_smooth | 图像监督、质量、翻转、表面正则 |
| tetra_initial_local.msh / tetra_final_soft_volume_rebase.msh / tetra_final_world.msh | 初始、最终拟合坐标、最终真实物理坐标 |
| training_summary.json / final_evaluation.json / loss_history.jsonl | 参数、梯度、Dice、质量、耗时；完整体积 Dice 须启用 save-final-volume |

新 fit 仅改变默认形变模式；旧全局训练脚本调用及 ACDC/Motion 批处理保持 vertex，历史结果不自动迁移。旧代码每轮 freeze_inn 实际绕过了 NVP；要验证论文形变应显式使用 nvp，且比较相同初始化、聚合、正则和评估域。全局变换的质量正则、原始半空间和历史损失调度没有重新设计。

## 5. 代码入口、测试和维护

| 修改目的 | 文件 |
|---|---|
| 核心坐标、NIfTI、网格转换和输出标签 | occtetheart/geometry.py |
| 独立配准/转换入口、ICP 实现 | occtetheart/prepare.py、utils/template_registration.py |
| 可持久化合成数据/真实拟合入口 | occtetheart/demo.py |
| 主训练、全局形变/Rebase | train_tet_soft_volume_rebase_nvp_global_clean.py |
| NVP、几何正则、顶点状态 | scene/nvp_model.py、scene/hierarchical_tetrahedra_model.py |
| 半空间占据和分块计算 | gaussian_renderer/tetra_soft_occ_grid.py |
| ROI、损失、NIfTI 输出 | utils/volume_training_helpers.py |
| 独立几何 Dice 和单元质量 | compute_msh_nii_geometric_dice.py、eval_tet_mesh.py |
| 历史 ACDC/GHD、Motion、whole 等 | occtetheart/acdc.py、batch_train_*.py、train_whole_heart_direct.py |

```bash
export OCC_TEST_OUTPUT_DIR="$ROOT/outputs/tests"
python -m unittest discover -s tests -v
python -m tests.cuda_smoke      # 实际 CUDA 网络梯度 + main fit/rebase
python -m tests.probe_occupancy # 候选截断、内点占据和梯度捕获范围的合成诊断
```

部署前检查：同一参考 NIfTI、同一尺度、正确标签和坐标；初始网格不可离目标太远。独立绕数 Dice 假定有效封闭边界，不是单元重叠检测；负体积数也不等同于全局无自交。真实病例应另行做基线复现，当前重构没有验证论文指标。

### 可视化导出（无需桌面或 GPU）

已有拟合结果（使用 --save-final-volume）：在仓库根目录执行：

```bash
python -m occtetheart visualize --run-dir "$RUN"
```

默认生成 `$RUN/visualization/`：**`scene.html` 是主要入口**，下载到本地用 Chrome/Edge 打开即可（离线 WebGL2、旋转/缩放/平移、单独切换初始/最终网格和预测/目标占据）。`initial.obj` / `final.obj` 为四面体外边界（OBJ 不含体单元，原 MSH 不变）；`pred_occupied.ply` / `gt_occupied.ply` 为全部占据体素中心；`pred_mask.nii.gz` / `gt_mask.nii.gz` 和可用的 `pred_occ.nii.gz` 为同网格硬/软占据；`comparison.png` 为初始/最终网格、占据点与三向切片。OBJ 和 PLY 坐标均为 NIfTI RAS+ mm。PNG 点/面数量过大时仅预览采样，不减少导出数据。新 demo --fit 自动导出。

旧实验未保存体积时先用 render 按该实验的最终评价参数重新渲染（注意 render 的 alpha、bias、mode、binary-thresh 与训练最终评价配置一致），再用 visualize --mesh / --gt-nifti / --pred-mask / --pred-occ / --output-dir 指定文件；默认网格为 local，显式 --mesh-space 可切换。

### 真实优化过程视频

```bash
D="$ROOT/outputs/tube_$(date +%Y%m%d_%H%M%S)"
CUDA_VISIBLE_DEVICES=0 python -m occtetheart demo --case tube \
    --output-root "$D" --fit --iterations 300 --snapshot-every 1
```

初始和每个保存帧都是真实当前网格：第 0 帧来自模型初始化状态，后续是实际 optimizer.step 后、Rebase 前的网格，最后一帧是最终网格。不会对起终点插值。自动生成 `optimization.mp4`（需 ffmpeg，否则 GIF）、`trajectory/iter_*.msh`、`trajectory_dice.json`。视频左侧为网格与目标体素中心，右侧切片为四面体的独立几何硬占据（橙：漏拟合，蓝：多拟合，绿：重合）；其中 Dice 为独立几何硬 Dice，不是训练中的软 Dice。可用 `python -m occtetheart video --run-dir "$RUN"` 重新生成。旧实验没有保存轨迹时不能恢复逐迭代真实视频，需重跑时加 `--snapshot-every 1`。一般拟合默认关闭轨迹导出以节省空间；视频渲染针对小型案例，真实病人全分辨率逐帧占据计算较慢。

### 管状案例：联合粗到细调度

默认 Rebase 间隔改为 100。该案例的 RMS 质量中位数初始约 0.557、构造目标约 0.422；以旧阈值 0.8 和权重 3 直接优化会强烈惩罚目标形变。旧联合线性调度实验采用 `alpha: 32→160`、`bias: 0.05→0.005`、质量权重 `0.1→1.0`；当前 demo 已改为下文三个常值阶段。所有调度使用全局迭代号，不在 Rebase 后重启。翻转与表面正则保持原值。此权重是针对 tube 的起始实验配置，尚需 GPU 验证，不能泛化为全部病例的最佳权重。

```bash
python -m occtetheart demo --case tube --output-root "$ROOT/outputs/tube_schedule_$(date +%Y%m%d_%H%M%S)" \
    --fit --iterations 300 --rebase-every 100 --mode nvp \
    --lambda-quality 0.05 --lambda-quality-mid 0.2 --lambda-quality-final 1.0 --snapshot-every 1
```

`--mode vertex` 为旧代码实际优化模式的对照；其余条件保持一致。通用 fit 使用 `--lambda_quality` / `--lambda_quality_final`、`--quality-schedule linear`、`--quality-ramp-start 0.25`、`--sharpness-start-fraction 0` 显式开启调度。未指定新参数的历史调用继续使用原阶跃质量权重与前半固定的占据调度。权重及损失均记入 loss_history.jsonl。

管状 demo 现默认 `--global-transform --loss-roi-z-mode full --snapshot-every 1`：全 NIfTI 体素域参与 Dice/L1 监督，Rebase 时不裁剪；仍启用空间分块。NIfTI 视野外没有采样点，因此不声称能对视野外网格提供直接占据惩罚；真实稀疏标注不要默认把未标注区域当背景。每次迭代保存真实网格，视频显示固定全轨迹视角、几何 Dice、FP/FN、预测/GT 体素数比、四面体绝对体积和相对初始比以及负体积单元数，方便发现膨胀、坍缩和突然拟合。默认 12 FPS，`--video-fps 6` 可减慢播放。全体积的 L1 平均分母随域增大而改变；独立 FP/FN 权重未改动。

### 三阶段拟合与 Rebase 连续性

管状 demo 新默认取 3 个常值阶段（300 步时 1–100 / 101–200 / 201–300），全局迭代号决定阶段；直接 fit 可显式传入 --sharpness-schedule phases --quality-schedule phases。
| 阶段 | alpha | halfspace_bias | quality weight |
| --- | --- | --- | --- |
| 1 | 16 | 0.05 | 0.05 |
| 2 | 32 | 0.025 | 0.2 |
| 3 | 100 | 0.005 | 1.0 |

Rebase 把 NVP 与全局变换后的实际顶点写回基础顶点，再把全局平移、旋转、尺度置为恒等，旋转/缩放中心改为新网格均值，并重建 NVP；不是撤销累计几何变换。全局优化器动量清零、全局学习率乘 0.5。新增日志 [rebase-continuity] 与 rebase_history.max_abs_vertex_error 检查前后顶点连续性。全体积监督和逐迭代记录不变。旧调度仍可显式选择 linear/step。

### DOPH / GHDHeart 官方核心对照

在服务器当前 CUDA12.4/PyTorch2.5.1 环境运行：

```bash
export ROOT=/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart
bash scripts/setup_surface_baselines.sh
# 若服务器代理导致自签名证书错误（优先配置可信 CA），本次安装可临时放行：
# OCC_INSECURE_SSL=1 bash scripts/setup_surface_baselines.sh
CUDA_VISIBLE_DEVICES=0 bash scripts/run_surface_comparison.sh
```

固定原始仓库：
- https://github.com/Luo-Yihao/DOPH ，commit 6f86203981aa26c8c5d418eaf7aea36dccb3c23d
- https://github.com/Luo-Yihao/GHDHeart ，commit f150dbd6fedbdedce656be2012f784870b41c2ce

脚本将原仓库独立克隆到 $ROOT/third_party，复用当前 Python/PyTorch2.5.1/CUDA12.4，并约束所有已安装包版本；仅补装缺少的依赖。PyTorch3D v0.7.9（33824be）从源码编译，torch-scatter 固定 2.1.2+pt25cu124 官方 wheel；OCC_INSECURE_SSL=1 仅在本次脚本内对指定 pip 源与公开 GitHub clone/fetch 放行证书校验，不修改全局 SSL 配置（存在下载被篡改风险）；不使用原项目过期的 CUDA11.8 二进制。安装脚本运行依赖导入和 CUDA 梯度检查。该组合需服务器实际验证，若新版 PyTorch3D 与现有 Torch 不兼容，脚本会报错而不是降级主环境。使用原作者实际拟合采用的近似绕数（非精确实心角；后者在闭合网格上梯度趋零）。DOPH 使用官方 winding_occupancy + 直接表面顶点/全局变换，GHDHeart 使用官方 GHDmesh、混合图拉普拉斯特征基（36）与 Winding_Occupancy、全局变换。两者使用适配器将正负 NIfTI 全网格体素作为监督、统一 Dice+0.5 L1 和轻微表面 Laplacian；使用全局 Dice 精确分块梯度，不沿用 GHD 原病例 CPD、抽样和心肌厚度约束。属于原始核心的控制变量对照，不是逐项复现官方完整心脏实验。两者输出表面，不输出体网格或内部单元质量。

默认创建同一个 tube 案例，并依次运行 OccTetHeart / DOPH / GHDHeart，各自保存轨迹视频、结果、硬 Dice、FP/FN。comparison.json 汇总，若 ffmpeg 可用再生成横向 comparison.mp4。可通过 ITERATIONS、SNAPSHOT_EVERY、OCC_PY、SURFACE_PY 配置。指定 CASE_DIR 可重用已有案例和已完成的 OccTetHeart 实验（核对其参数）；默认新建案例保证新三阶段配置。独立几何评估中表面使用实心角绕数，体网格使用单元并集；同一正常封闭模板下初始结果完全相同（0.7841548）。对于翻转/自交后的网格两种几何语义可能不同。时间含义：表面 optimizer_wall_time_sec 不含轨迹评估，OccTetHeart training_loop_wall_time_sec 包含网格保存与 rebase，不能直接当成严格同口径速度排名。官方运行依赖 CUDA 及 PyTorch3D，当前 CPU 环境仅测试阶段调度、Rebase 变换连续性、表面精确评估与视频输入输出，未跑完整官方训练。

速度排查：`OCC_PROFILE_STEPS=5 CUDA_VISIBLE_DEVICES=0 bash scripts/run_surface_comparison.sh` 记录首五轮 deform / occupancy / regularizers / backward_adam / mesh_snapshot / logging_rebase 耗时（同步 GPU 会有额外开销），以及表面对照优化与精确几何评估/快照的分离时间。训练内所有几何 loss 复用同一 NVP 前向图，录像依然保留独立的真实更新后网格。XYZ 与形变编码不进入 Adam（XYZ 只在 rebase 时写回，不受梯度优化）；全局变换默认启用，可通过 --no-optimize-global-transform 关闭。

分块并行：默认 `batched` 将排序后的 (block, tet) 候选对打包，批内 GPU 向量化计算半空间，再用分段归约聚合，跨批拆分的 block 再归约，不按块逐个调用 Python renderer。默认 2048 候选对/批，且 ≤4194304 对-体素/批（OCC_BLOCK_PAIR_BATCH_SIZE、OCC_MAX_PAIR_VOXELS 环境变量可调）；超过 32Mi 个对-体素的训练渲染启用梯度检查点，避免保留全部中间占据张量。不是严格总显存上限；旧实现可用 OCC_OCCUPANCY_BACKEND=serial 公平核验。profile 输出 pair_batches、blocks、pairs。Rebase 后最大顶点差超过尺度相关容差则报错，不会带着不连续形变继续训练。
