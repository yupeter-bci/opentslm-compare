# CPDG SleepEDF 3090 快速开始

在 Windows 的 Anaconda Prompt 中进入 **OpenTSLM 仓库根目录**。需要 Conda 环境 `opentslm`、Python 3.10+、支持 BF16 的 CUDA 版 PyTorch，以及仓库依赖。归档所用版本为 PyTorch 2.9.1、Transformers 4.57.3、PEFT 0.18.0。首次运行从 Hugging Face 读取官方 Sleep-SP checkpoint 和 Llama 3.2 1B 底座，后者需要账号授权。已完整缓存时可离线运行，也可以用 `--checkpoint` 和 `--base-model` 指向本地文件和快照目录。

~~~bat
git fetch origin exp/cpdg-3090
git checkout exp/cpdg-3090
conda activate opentslm
set CUDA_VISIBLE_DEVICES=0
python -B scripts\train_sleep_cpdg_3090.py --gpu 0 --smoke-test
python -B scripts\train_sleep_cpdg_3090.py --gpu 0
~~~

从 PowerShell 运行时，使用 `$env:CUDA_VISIBLE_DEVICES="0"` 设置显卡。脚本会自动查找归档版本的 `sleep_cot.csv`，包括 `src/data/sleep/sleep_cot.csv`。如果 CSV 在其他位置，在命令末尾追加 `--sleep-csv "C:\path\to\sleep_cot.csv"`。Smoke test 使用少量真实窗口执行一次三分支梯度更新、一次候选打分及短生成。15 秒是暖缓存目标，首次下载和磁盘读取另计。

第二张 3090 可在另一个终端独立运行，使用新的输出目录。CUDA 可见设备重新编号后，进程中的 GPU 索引仍是 0。两个进程各自使用一张卡。

~~~bat
conda activate opentslm
set CUDA_VISIBLE_DEVICES=1
python -B scripts\train_sleep_cpdg_3090.py --gpu 0 --lr-lora 1e-4 --output-dir outputs/exp_cpdg_3090_lr1e4
~~~

PowerShell 中对应 `$env:CUDA_VISIBLE_DEVICES="1"`。两个进程各自读入同一份只读 CSV。默认每步 16 个干净样本、6 对反事实样本和 4 个 Sent 0 样本。24 GiB 3090 的峰值显存规划为约 10–14 GiB，实际值以 `training_history.json` 为准。验证门以每次约 3–4 分钟为目标，约 30 分钟是早期诊断的规划值，取决于磁盘、解码长度和显卡吞吐。可用 `--eval-batch 16` 降低验证生成批大小。

## GPU 1 上的 Stage 4 预设

在 PowerShell 的仓库根目录运行。以下两个训练命令使用同一张卡，请按需选择一个。

~~~powershell
conda activate opentslm
$env:CUDA_VISIBLE_DEVICES="1"
python -B scripts\train_sleep_cpdg_3090.py --gpu 0 --stage4-from-m4-uv --output-dir outputs/exp_cpdg_3090_stage4_m4_uv
# HAR-SP
python -B scripts\train_sleep_cpdg_3090.py --gpu 0 --stage4-from-har --output-dir outputs/exp_cpdg_3090_stage4_har
~~~

两个预设在 CPDG 三分支目标上使用官方 Stage 4 的训练设置。最多 60 轮，早停耐心值为 5，编码器学习率为 `2e-4`，投影器和 LoRA 学习率均为 `1e-4`，线性调度的 warmup 比例为 `0.03`，AdamW 权重衰减为 `0.01`，梯度裁剪阈值为 `1.0`。HAR-SP 载入已有 LoRA，EEG 提示统计量使用 `v`。M4-SP 初始化新的 LoRA（`r=16`、`alpha=32`），干净样本和常规评估的 EEG 提示使用实际微伏统计量（`uv`），反事实配对和 Swap-EEG 评估使用两侧共享的固定提示。可通过 `--checkpoint`、`--sleep-stats-unit`、`--epochs`、`--patience`、`--lr-enc`、`--lr-proj`、`--lr-lora`、`--warmup-frac` 和 `--scheduler` 覆盖预设值。

每轮用全部 930 个干净验证窗口计算 `val_clean_loss`，取逐窗口损失的平均值。损失比此前最佳值低超过 `0.0001` 时保存 `checkpoints/best_val_loss.pt`，连续 5 轮未达该改善幅度时停止。预设关闭第 2 轮诊断早停，在第 1、2 轮、每 3 轮及末轮报告 Clean Val Macro-F1、Sent 0 Macro-F1 和未见前缀的 Swap-EEG 双正确率。`checkpoints/best.pt` 取这些评估轮次中干净验证 Macro-F1 最高的权重，同分时取 `val_clean_loss` 较低的一轮，再同分时取较早的一轮。自动测试使用 `best.pt`，两种 checkpoint 的选择规则记录在 `training_history.json` 和报告中。使用 `--resume` 或 `--eval-only` 时，脚本自动读取 checkpoint 保存的起始模型及运行设置。恢复训练时，指定原来的 `--output-dir` 并保留相应的 `epoch_*.pt`。

## 默认四轮实验的验证诊断

第 1、2 轮使用同一批验证窗口和同一套固定前缀，与训练前即时测得的官方模型比较。GREEN 表示达到门限，YELLOW 表示第一轮出现风险或输出长度中位数低于 60，RED 表示第二轮达到停止条件。第二轮红灯条件为干净 Macro-F1 下降超过 4 个百分点、无效或异常输出超过 8%、长度中位数低于 40，或两组未见前缀的双正确率增幅都小于 10 个百分点。红灯时写出 checkpoint 及 `early_stop_diagnostic.json`。可用 `--no-early-stop` 继续，或者用 `--eval-only` 对诊断 checkpoint 单独评估。

~~~bat
python -B scripts\train_sleep_cpdg_3090.py --gpu 0 --resume outputs/exp_cpdg_3090/checkpoints/epoch_2.pt --no-early-stop
python -B scripts\train_sleep_cpdg_3090.py --gpu 0 --eval-only outputs/exp_cpdg_3090/checkpoints/best.pt
~~~

完整训练自动评估干净验证 Macro-F1 最佳的 checkpoint。正式 Sent 0 表沿用归档 no-CoT 提示和六候选联合概率，报告另列训练所用原始提示下强制 `Answer:` 的结果。存档 GPT-4o 的“未见”按存档供体库定义，汇总另列 CSV 训练首句重合率。随机切口的两个接缝 token 保持屏蔽，分叉损失取两侧都可监督的首个不同 token。输出长度和非法生成率由诊断实测。

默认结果在 `outputs/exp_cpdg_3090/`。建议回传以下文件。

- `CPDG_3090_REPORT.md`、`summary_cpdg_3090.json`、`fig1_cpdg_3090_results.png` 和 `sha256.json`。
- `csv_inspect/cpdg_test_930.csv` 和 `csv_inspect/cpdg_empty_shell_n3_35_audit.csv`，均为可直接在 Excel 打开的 UTF-8-SIG。
- `training_history.json`，以及红灯时的 `early_stop_diagnostic.json`。继续训练需要对应的 `checkpoints/epoch_*.pt`。
