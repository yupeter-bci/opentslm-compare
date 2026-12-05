[CmdletBinding()]
param(
    [string]$Python = $env:PYTHON_BIN,
    [string]$SleepCsv,
    [string]$LlmId,
    [string]$M4Checkpoint,
    [string]$BaselineDir,
    [string]$Gpu = $env:GPU_ID,
    [int]$EvalBatchSize = 16
)

$ErrorActionPreference = 'Stop'
if (-not $Python) { $Python = 'python' }
if (-not $Gpu) { $Gpu = '0' }
$runner = Join-Path $PSScriptRoot 'run_m2_v2_cb_w02_l025_3090.py'
$runArguments = @('--gpu', $Gpu, '--eval_batch_size', $EvalBatchSize)
if ($SleepCsv) { $runArguments += @('--sleep_csv', $SleepCsv) }
if ($LlmId) { $runArguments += @('--llm_id', $LlmId) }
if ($M4Checkpoint) { $runArguments += @('--m4_ckpt', $M4Checkpoint) }
if ($BaselineDir) { $runArguments += @('--baseline_dir', $BaselineDir) }

& $Python -X utf8 -B -u $runner @runArguments
exit $LASTEXITCODE
