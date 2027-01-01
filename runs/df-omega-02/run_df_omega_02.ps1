<#
Ready-to-launch DF-OMEGA-02 runner (strictly serialized via vramorama, resumable, zero active-job disruption).
Usage:
  powershell -NoProfile -ExecutionPolicy Bypass -File runs\df-omega-02\run_df_omega_02.ps1 `
    -WorkDir "<WORK_DIR>" `
    -ParentWeights "<PARENT_SAFETENSORS>" `
    -InitAdapter "<SCALE_04_V2_SAFETENSORS>" `
    -MicroBs 1 -GradAccum 8 -GradCheckpoint
#>
param(
  [Parameter(Mandatory=$true)][string]$WorkDir,
  [Parameter(Mandatory=$true)][string]$ParentWeights,
  [Parameter(Mandatory=$true)][string]$InitAdapter,
  [int]$MicroBs = 1,
  [int]$GradAccum = 8,
  [switch]$GradCheckpoint = $true,
  [string]$Vram = "8G",
  [string]$PythonExe = "python",
  [string]$VramoramaExe = "vramorama",
  [string[]]$After = @()
)
$ErrorActionPreference = "Stop"

$TrainDir = Join-Path $WorkDir "runs"
$EvalDir  = Join-Path $WorkDir "evals"
$PackDir  = Join-Path $WorkDir "packs"
New-Item -ItemType Directory -Force -Path $TrainDir, $EvalDir | Out-Null

$AfterArgs = @()
foreach ($a in $After) { $AfterArgs += @("--after", $a) }
$GcArgs = @()
if ($GradCheckpoint) { $GcArgs += "--grad-checkpoint" }

# 0. Evaluate frozen w0 baseline (Aleph Scale-04 V2)
& $VramoramaExe run --vram $Vram --max-commit 92 --guard-power 60 --restart 3 --owner "df-omega02-eval-w0" @AfterArgs -- `
  $PythonExe -u -m df_omega02.evaluate `
  --label "w0_s04_v2" --arm-id "w0_frozen" --wave 0 `
  --adapter $InitAdapter `
  --out (Join-Path $EvalDir "w0_s04_v2.json")

# 1. Train & evaluate all four matched arms sequentially (resumable per wave)
$Arms = @("arm_a_uniform", "arm_b_frozen_deficit", "arm_c_omega22", "arm_d_omega23_private")
foreach ($Arm in $Arms) {
  $ArmPack = Join-Path $PackDir $Arm
  $ArmOut  = Join-Path $TrainDir $Arm
  & $VramoramaExe run --vram $Vram --max-commit 92 --guard-power 60 --restart 5 --owner "df-omega02-train-$Arm" -- `
    $PythonExe -u -m df_omega02.train `
    --arm-id $Arm --arm-pack-dir $ArmPack --out-dir $ArmOut `
    --parent-weights $ParentWeights --init-adapter $InitAdapter `
    --micro-bs $MicroBs --grad-accum $GradAccum @GcArgs `
    --lr 2e-5 --min-lr-ratio 0.1 --warmup-sup 64000 --total-sup-horizon 2048000 `
    --update-rms 0.18 --muon-beta 0.95 --ns-steps 5 --seed 20270102

  foreach ($W in 1..4) {
    $AdPath = Join-Path $ArmOut ("{0}_w{1}.safetensors" -f $Arm, $W)
    $OutEv  = Join-Path $EvalDir ("{0}_w{1}.json" -f $Arm, $W)
    & $VramoramaExe run --vram $Vram --max-commit 92 --guard-power 60 --restart 3 --owner "df-omega02-eval-$Arm-w$W" -- `
      $PythonExe -u -m df_omega02.evaluate `
      --label ("{0}_w{1}" -f $Arm, $W) --arm-id $Arm --wave $W `
      --adapter $AdPath --out $OutEv
  }
}

# 2. Analyze AULC, root-clustered paired bootstrap 95% CIs, McNemar, and learning-curve chart
& $PythonExe -u -m df_omega02.analyze `
  --eval-dir $EvalDir --train-dir $TrainDir `
  --out-json "runs/df-omega-02/analysis.json" `
  --out-png  "runs/df-omega-02/learning_curves.png"
