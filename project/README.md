# 十二导联心电的基线漂移对照实验

同一个 1D ResNet18 骨干分别用于四组独立训练：平滑波形、DP1、波形 + DP1、波形 + DP1 + DP2。每条记录保留 500 Hz 下的完整 10 秒。五个诊断标签为 NORM、MI、STTC、CD、HYP，可同时为阳性。

| 模型名 | 输入通道顺序 | 单条形状 |
|---|---|---|
| `waveform` | 平滑波形 | `[12,5000]` |
| `dp1` | DP1 | `[12,5000]` |
| `waveform_dp1` | 平滑波形、DP1 | `[24,5000]` |
| `waveform_dp1_dp2` | 平滑波形、DP1、DP2，各占 12 通道 | `[36,5000]` |

第四组用于与 `waveform_dp1` 比较加入 DP2 的效果，各组分别从头训练。本地四组模型均已完成 30 轮训练和 6 dB 基线漂移配对测试。

## 环境与运行顺序

本项目使用 Windows、Python 3.12 和 AMD ROCm 版 PyTorch。当前工作区可在 PowerShell 中从仓库根目录执行以下命令。重新配置环境时先安装与显卡兼容的 AMD PyTorch，再安装其余依赖。[AMD Windows 安装文档](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/)

```powershell
$python = '.\.venv-rocm\Scripts\python.exe'
& $python -m pip install -r project/requirements.txt
& $python project/preprocessing/download_data.py
& $python project/preprocessing/prepare_data.py
& $python project/preprocessing/generate_test_bw.py
# 每次选择其中一行，只训练对应模型
& $python project/training/train_waveform.py
& $python project/training/train_dp1.py
& $python project/training/train_waveform_dp1.py
& $python project/training/train_waveform_dp1_dp2.py

# 对已完成训练的模型执行配对测试，汇总已有模型结果
& $python project/evaluation/evaluate_baseline.py
```

已有配对清单 `project/data/derived/test_bw_6db/test.csv` 和对应波形时，直接从训练入口开始。每个入口只启动一个模型，读取本模型的 `last.pt` 从完整轮次恢复。轮数和批大小在各自入口配置，优化器等公共设置位于 `training/baseline_training.py`。每个输出目录同时运行一个训练进程。

仅新增二阶融合实验时，运行 `train_waveform_dp1_dp2.py` 即可，复用已有数据和测试配对，无需重训前三组。默认沿用 30 轮、batch size 32、种子 42、FP32、AdamW（学习率 0.001、权重衰减 0.0001）和无类别加权 BCE。独立输出目录为 `project/outputs/resnet18/waveform_dp1_dp2/`。该入口训练结束后自动显示五类验证报告和原始／基线漂移测试对照，并合并已有模型的结果表，无需再次推理前三组。

## 数据与指标

训练进行中可另开 PowerShell，在仓库根目录运行 `& .\.venv-rocm\Scripts\python.exe project/training/baseline_training.py`，从现有最佳检查点读取验证分类表。该命令也支持此前启动的训练。

每轮训练结束后，终端显示原始验证集五个标签及宏平均的 AUROC、AP、F1、精确率和召回率，末列为本轮按验证 F1 选择的逐类阈值。训练结束时终端再次显示最佳轮次的分类表，并将其保存为模型目录下的 `best_validation_report.txt`。新版训练入口在本模型训完后自动评估配对测试集。终端对每项指标并排列出原始值、6 dB 基线漂移值及下降量，每个模型目录 evaluation/<模型名>/ 下保存 macro_comparison.csv 和 per_class_comparison.csv。已在旧版入口启动的训练可在结束后运行配对评估脚本补测。

- PTB-XL v1.0.3 使用 500 Hz 记录和官方诊断映射，按患者分折。1–8 折原始训练 17,084 条，第 9 折原始验证 2,146 条，第 10 折测试 2,158 条。数据使用 CC BY 4.0，发表时引用数据集及原始论文。[PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/)
- NSTDB v1.0.0 使用双通道基线漂移记录 `bw`。同一测试记录在原始版与漂移版共享标签，6 dB 按平滑前各导联去均值有效值确定。数据使用 Open Data Commons Attribution License v1.0。[NSTDB](https://physionet.org/content/nstdb/1.0.0/)
- 三点居中平均采用端点复制，漂移版先加噪再平滑。DP1、DP2 分别从当前版本平滑后的波形求一阶、二阶差分，再将差分从非正到正编码为 +1、从非负到负编码为 −1，其余为 0。DP1 前两点、DP2 前三点为 0，事件对齐到后一差分所使用的最后一个采样点。DP2 不从 DP1 事件序列计算，也无需离线生成 DP 数据。训练、评估和单条预测共用此流程。
- 每组用原始验证集宏 AUROC 选模，并列时选验证损失较低者；用最佳轮次验证 F1 拟合五个阈值，同一组阈值用于两种测试条件。
- 结果位于 `project/outputs/resnet18/evaluation/`。宏平均见 `macro_comparison.csv`，逐类见 `per_class_comparison.csv`。两表均报告 AUROC、AP、F1、精确率、召回率及原始值减漂移值。各模型子目录含逐记录预测和阈值。
- 汇总只纳入已有完整对照表的模型，缺少两张表中的任意一张会报错。前三组结果为 15 行宏平均、75 行逐类指标；四组齐全后为 20 行、100 行。原始值、漂移值和下降量始终并列，每模型另存 4,316 行预测。第四组结果位于 `evaluation/waveform_dp1_dp2/`，训练并评估完成后才生成。

## 单条预测

在 `project/inference/predict_baseline.py` 的 `main()` 设置最佳检查点和输入波形路径，执行 `& $python project/inference/predict_baseline.py`。WFDB 输入使用无扩展名的记录路径，NPY 输入使用按标准导联排列的 mV 数组，形状为 `[12,5000]`。输出包含五个概率、五个阈值及达到阈值的标签。

二阶融合训练完成后，将 `checkpoint` 设为 `RUNS / "waveform_dp1_dp2/best.pt"`；模型名会从检查点读取，并自动构造 36 通道输入。
