[CmdletBinding()]
param(
    [string]$Python = $env:PYTHON_BIN,
    [string]$SleepCsv = $env:SLEEP_COT_CSV,
    [string]$LlmId = $env:LLM_ID,
    [string]$M4Checkpoint = $env:M4_CKPT,
    [string]$BaselineDir = $env:BASELINE_UV_DIR,
    [string]$Gpu = $env:GPU_ID
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not $Python) { $Python = 'python' }
if (-not $LlmId) { $LlmId = 'meta-llama/Llama-3.2-1B' }
if (-not $BaselineDir) { $BaselineDir = 'results/sleep_from_m4_uv' }
if (-not $Gpu) { $Gpu = '0' }
$pythonExecutable = (Get-Command -Name $Python -CommandType Application).Source

$originalEncoding = [Console]::OutputEncoding
Push-Location -LiteralPath (Join-Path $PSScriptRoot '..')
try {
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    if (-not $SleepCsv) {
        $SleepCsv = 'src/data/sleep/sleep_cot.csv'
        if (-not (Test-Path -LiteralPath $SleepCsv -PathType Leaf) -and
            (Test-Path -LiteralPath 'data/sleep/sleep_cot.csv' -PathType Leaf)) {
            $SleepCsv = 'data/sleep/sleep_cot.csv'
        }
    }
    if (-not (Test-Path -LiteralPath $SleepCsv -PathType Leaf)) {
        throw "Sleep-CoT CSV missing: $SleepCsv. Pass -SleepCsv with the existing dataset path."
    }

    $auditDir = 'outputs/method2_audit'
    $experimentName = 'sleep_from_m4_uv_m2_w01_l1'
    $experimentDir = Join-Path 'outputs' $experimentName
    New-Item -ItemType Directory -Path $experimentDir -Force | Out-Null
    $runLog = Join-Path $experimentDir 'run.log'

    function Invoke-LoggedPython {
        param([string[]]$Arguments)
        # The progress bars and Python diagnostics use stderr in both Windows PowerShell versions.
        $ErrorActionPreference = 'Continue'
        $PSNativeCommandUseErrorActionPreference = $false
        & $pythonExecutable -X utf8 -u @Arguments 2>&1 |
            ForEach-Object { $_.ToString() } |
            Tee-Object -FilePath $runLog -Append -ErrorAction Stop
        if ($LASTEXITCODE -ne 0) {
            throw "$($Arguments[0]) exited with code $LASTEXITCODE. See $runLog."
        }
    }

    $auditFiles = 'train_phys_audit.csv', 'val_phys_audit.csv'
    $needsAudit = $false
    foreach ($file in $auditFiles) {
        $path = Join-Path $auditDir $file
        if (-not (Test-Path -LiteralPath $path -PathType Leaf) -or (Get-Item -LiteralPath $path).Length -eq 0) {
            $needsAudit = $true
        }
    }
    if ($needsAudit) {
        Invoke-LoggedPython @(
            'scripts/audit_sleep_train_physics.py', '--sleep-csv', $SleepCsv, '--output-dir', $auditDir,
            '--tokenizer', $LlmId, '--allow-tokenizer-download'
        )
    }

    $runArguments = @(
        'experiment/uv_fix/run_m4_uv.py', '--use_method2_loss', '--hard_cot_weight', '0.1',
        '--ans_loss_weight', '1.0', '--early_stop_metric', 'ans_loss', '--sleep_stats_unit', 'uv',
        '--batch_size', '4', '--seed', '42', '--gradient_checkpointing', '--sleep_csv', $SleepCsv,
        '--llm_id', $LlmId, '--gpu', $Gpu, '--results_root', 'outputs', '--exp_name', $experimentName,
        '--audit_dir', $auditDir, '--baseline_dir', $BaselineDir
    )
    if ($M4Checkpoint) { $runArguments += @('--m4_ckpt', $M4Checkpoint) }
    Invoke-LoggedPython ($runArguments + '--skip_post_eval')
    Invoke-LoggedPython ($runArguments + '--eval_only')
}
finally {
    Pop-Location
    [Console]::OutputEncoding = $originalEncoding
}
