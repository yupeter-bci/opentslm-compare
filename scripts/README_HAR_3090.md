# HAR-CoT Lean-M1 + CPDG-v2 · RTX 3090

## 启动 / Launch

在远程机器的 OpenTSLM 仓库根目录打开 PowerShell，并激活 OpenTSLM Conda 环境。将三份官方 HAR-CoT CSV 放到 `data/har_cot`，或传入 `--har-dir` 指向现有数据目录。默认从缓存的 `OpenTSLM/llama-3.2-1b-m4-sp` 加载 target-naïve Stage 2 encoder 和 projector，并在 `meta-llama/Llama-3.2-1B` 上新建 LoRA。

Run from the OpenTSLM repository root in the remote Conda environment. The command uses physical GPU 0. The script discovers the three official CSVs under `data/har_cot` and several existing checkout locations.

```powershell
conda activate opentslm
$env:CUDA_VISIBLE_DEVICES = '0'
$env:HF_HUB_OFFLINE = '1'
python -B scripts/train_har_lean_m1_cpdg_v2.py --checkpoint OpenTSLM/llama-3.2-1b-m4-sp --device cuda:0 --mode lean-m1-cpdg-v2 --per-step 32 --micro-batch 8 --epochs 10 --patience 3 --output-dir outputs/har_lean_m1_cpdg_v2
```

缓存缺失时可开启联网下载。仅在使用经过验证的 Hugging Face 镜像时设置 `HF_ENDPOINT`。官方 HAR CSV 缺失时，`--auto-download` 调用仓库自带的数据下载器。

For a cold Hugging Face cache, remove `HF_HUB_OFFLINE` before launching. The official endpoint is shown below. Set `HF_ENDPOINT` to your configured mirror URL if needed. Once both snapshots are cached, restore `HF_HUB_OFFLINE=1`.

```powershell
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
$env:HF_ENDPOINT = 'https://huggingface.co'
```

## 恢复 / Resume

保留原始训练参数和 checkpoint 目录。传入最后完整保存的 `epoch_k.pt`。下面的示例从第 3 轮恢复。Keep the run's original training arguments and checkpoint directory. This example resumes after epoch 3.

```powershell
$env:CUDA_VISIBLE_DEVICES = '0'
$env:HF_HUB_OFFLINE = '1'
python -B scripts/train_har_lean_m1_cpdg_v2.py --checkpoint OpenTSLM/llama-3.2-1b-m4-sp --device cuda:0 --mode lean-m1-cpdg-v2 --per-step 32 --micro-batch 8 --epochs 10 --patience 3 --output-dir outputs/har_lean_m1_cpdg_v2 --resume outputs/har_lean_m1_cpdg_v2/checkpoints/epoch_3.pt
```

## 仅评估 / Evaluation only

Run from the remote repository root to evaluate the saved checkpoints on physical GPU 1.

```powershell
conda activate opentslm
$env:CUDA_VISIBLE_DEVICES = '1'
$env:HF_HUB_OFFLINE = '1'
python -B scripts/train_har_lean_m1_cpdg_v2.py --eval-only --har-dir 'C:\LXY\OpenTSLM-Reproduction\src\data\har_cot' --device cuda:0 --mode lean-m1-cpdg-v2 --eval-batch 32 --output-dir outputs/har_lean_m1_cpdg_v2
```

The command evaluates `checkpoints/best_val_loss.pt` in `--output-dir` and, if `checkpoints/best.pt` has a different SHA-256, evaluates it in `best_f1_evaluation/`. Add `--eval-checkpoint <path_to_checkpoint.pt>` to evaluate one checkpoint in `--output-dir`. The script verifies the saved mode and feature normalization before evaluation. Once greedy clean decoding finishes, its rows are saved under `cache/`. A retry reuses matching rows for the same checkpoint, split files, base model, and generation limit, then reruns the remaining evaluation stages.

## 时间与结果 / Runtime and results

- 每轮 2,142 个 optimizer steps，验证和最终评估另计。本地两步测速只支持粗略估计。The RTX 5060 Ti took roughly 7 seconds per micro-batch-8 optimizer step. Assuming the 3090 completes the same workload 1.5–2× faster, allow roughly 2–3 hours per training epoch until the remote progress bar provides a measured ETA. The original 45–55 minute target is unverified. Early stopping uses the 2,000-window stratified validation clean loss with patience 3.
- 保留官方测试集的 8,222 个窗口，同时报告剔除 train 或 validation 完全重复波形后的 7,944 个窗口。Archived official har-sp scored 71.50% / 63.80% on the 8,084-window train-only filter. Refiltering its archived predictions on the same 7,944 windows used here gives 71.79% accuracy and 64.05% Macro-F1.
- 训练日志、检查点、所有评估及 SHA-256 清单保存在输出目录。The terminal prints the absolute output path at completion. Each model ablation has its own `--mode` value and should use a separate output directory.

## 本地校验 / Local verification

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = '0'
& 'D:\Anaconda\envs\opentslm\python.exe' -B scripts/train_har_lean_m1_cpdg_v2.py --cpu-selftest
& 'D:\Anaconda\envs\opentslm\python.exe' -B scripts/train_har_lean_m1_cpdg_v2.py --smoke-test --output-dir outputs/smoke_har_lean_m1_cpdg_v2
& 'D:\Anaconda\envs\opentslm\python.exe' -B scripts/train_har_lean_m1_cpdg_v2.py --eval-only --eval-checkpoint outputs/smoke_har_lean_m1_cpdg_v2/checkpoints/smoke_step_2.pt --output-dir outputs/smoke_har_lean_m1_cpdg_v2
```

GPU smoke measures two optimizer steps at each of micro-batch 8 and 4. It selects micro-batch 4 for the local evaluation if micro-batch 8 exceeds 12.5 GiB of peak CUDA reserved memory. The separate 24 GiB RTX 3090 command above uses micro-batch 8. Evaluating the saved smoke checkpoint uses the same miniature audit as `--smoke-test`.
