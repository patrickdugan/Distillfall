<#
Ready-to-launch PORTSIM-DISTILL-01 bounded pilot runner (strictly via vramorama, resumable).
Usage:
  powershell -NoProfile -ExecutionPolicy Bypass -File runs\portsim-distill-01\run_portsim_distill_01.ps1 `
    -WorkDir "<WORK_DIR>" `
    -ParentWeights "<PARENT_SAFETENSORS>" `
    -InitAdapter "<SCALE_04_V2_SAFETENSORS>" `
    -TokDir "<ALEPH_TOK_DIR>" `
    -After "owner:d-adapter-03-run"
#>
param(
  [Parameter(Mandatory=$true)][string]$WorkDir,
  [Parameter(Mandatory=$true)][string]$ParentWeights,
  [Parameter(Mandatory=$true)][string]$InitAdapter,
  [Parameter(Mandatory=$true)][string]$TokDir,
  [int]$Epochs = 2,
  [int]$MicroBs = 1,
  [int]$GradAccum = 8,
  [int]$MaxNew = 1536,
  [string]$Vram = "9G",
  [string]$PythonExe = "python",
  [string]$VramoramaExe = "vramorama",
  [string]$RunnerDir = "",
  [string[]]$After = @()
)
$ErrorActionPreference = "Stop"
if ($RunnerDir) { $env:ALEPH_SCALE05_RUNNER_DIR = $RunnerDir }

$OutDir  = Join-Path $WorkDir "train"
$EvalDir = Join-Path $WorkDir "evals"
$ValJsonl = Join-Path $WorkDir "val_tasks.jsonl"
New-Item -ItemType Directory -Force -Path $OutDir, $EvalDir | Out-Null

$AfterArgs = @()
foreach ($a in $After) { $AfterArgs += @("--after", $a) }

# 0. Frozen Scale-04 V2 baseline on held-out 12-root validation split (eval.parquet stays SEALED!)
& $VramoramaExe run --vram $Vram --max-commit 92 --guard-power 60 --restart 3 --owner "portsim-distill01-eval-e0" @AfterArgs -- `
  $PythonExe -u -m portsim_distill_01.evaluate `
  --label "e0_frozen_scale04_v2" `
  --val-jsonl $ValJsonl --parent-weights $ParentWeights --adapter $InitAdapter --tok-dir $TokDir `
  --max-new $MaxNew --seq-len 6144 --out-json (Join-Path $EvalDir "e0_frozen_scale04_v2.json")

# 1. Bounded 2-epoch LoRA pilot (~614 train rows / 50 roots, untruncated 6K, prompt masked)
& $VramoramaExe run --vram $Vram --max-commit 92 --guard-power 60 --restart 5 --owner "portsim-distill01-train" -- `
  $PythonExe -u -m portsim_distill_01.train `
  --work-dir $WorkDir --out-dir $OutDir `
  --parent-weights $ParentWeights --init-adapter $InitAdapter `
  --epochs $Epochs --micro-bs $MicroBs --grad-accum $GradAccum --grad-checkpoint `
  --lr 3e-5 --min-lr-ratio 0.1 --update-rms 0.18 --muon-beta 0.95 --ns-steps 5 --seed 20270102

# 2. Evaluate each epoch checkpoint against identical val roots
foreach ($Ep in 1..$Epochs) {
  $Ad = Join-Path $OutDir ("portsim_distill_01_e{0}.safetensors" -f $Ep)
  $Ev = Join-Path $EvalDir ("e{0}.json" -f $Ep)
  & $VramoramaExe run --vram $Vram --max-commit 92 --guard-power 60 --restart 3 --owner "portsim-distill01-eval-e$Ep" -- `
    $PythonExe -u -m portsim_distill_01.evaluate `
    --label ("portsim_distill_01_e{0}" -f $Ep) `
    --val-jsonl $ValJsonl --parent-weights $ParentWeights --adapter $Ad --tok-dir $TokDir `
    --max-new $MaxNew --seq-len 6144 --out-json $Ev
}
