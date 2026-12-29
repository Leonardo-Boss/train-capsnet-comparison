# Retraining runner: preflight checks -> progress bar + ETA -> sequential runs.
# Usage (from this directory):
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Filter deit_tiny_dfire*
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Python C:\path\to\python.exe
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -NoSkipCompleted
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -AllowCpu
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -NoDownload
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -DataDir D:\datasets
#
# Checks (fails fast, before any training): configs present, python imports,
# CUDA available, disk space, and datasets resolvable (see below).
# Progress is weighted by estimated run time (fractions differ 100x in cost),
# not just run count; the ETA is recalibrated live from elapsed/weighted-done.
# Runs already finished (metrics.csv reaches epoch 100 + model_best.pth) are
# skipped unless -NoSkipCompleted. Interrupted runs resume via train.py.
# Failing runs are logged, skipped, listed in failed.txt, exit code 1.

param(
    [string]$Filter = "*",
    [string]$Python = "python",
    [switch]$NoSkipCompleted,
    [switch]$AllowCpu,
    [switch]$NoDownload,
    [string]$DataDir = "",
    [string]$HboDataDir = "C:\Research\hbo-comparison-main\hbo-comparison-main\data"
)

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

# --- helpers ---------------------------------------------------------------
function Format-Duration([double]$Seconds) {
    if ($Seconds -lt 0) { $Seconds = 0 }
    $ts = [TimeSpan]::FromSeconds([math]::Round($Seconds))
    if ($ts.TotalDays -ge 1) {
        return ("{0}d {1}h {2}m" -f [int]$ts.TotalDays, $ts.Hours, $ts.Minutes)
    }
    if ($ts.TotalHours -ge 1) {
        return ("{0}h {1}m" -f [int]$ts.TotalHours, $ts.Minutes)
    }
    return ("{0}m {1}s" -f $ts.Minutes, $ts.Seconds)
}

function Test-Completed([string]$Name, [string]$RunId) {
    $metrics = "saved\log\$Name\$RunId\metrics.csv"
    $best = "saved\models\$Name\$RunId\model_best.pth"
    if (-not (Test-Path $best)) { return $false }
    if (-not (Test-Path $metrics)) { return $false }
    $last = Get-Content $metrics -Tail 1
    if (-not $last) { return $false }
    $epoch = ($last -split ",")[0].Trim()
    return ($epoch -eq "100")
}

# Estimated seconds/epoch at f=0.33 on the Windows server, measured from
# resultados/results-2 final retraining (100 ep, mean wall_sec/100).
$Rate = @{
    "deit_tiny|cifar_10"    = 18.01
    "deit_tiny|dfire"       = 19.77
    "ecaps|cifar_10"        = 8.39
    "ecaps|dfire"           = 10.01
    "mobilenetv3|cifar_10"  = 23.19
    "mobilenetv3|dfire"     = 21.30
    "resnet18|cifar_10"     = 10.78
    "resnet18|dfire"        = 16.02
}

# --- preflight checks --------------------------------------------------------
$errors = @()
$warnings = @()
Write-Host "== Preflight checks =="

$cfgs = @(Get-ChildItem "configs\$Filter.yaml" -ErrorAction SilentlyContinue | Sort-Object Name)
if ($cfgs.Count -eq 0) {
    $errors += "No configs matched configs\$Filter.yaml (run: python make_configs.py)"
}

$pyCmd = Get-Command $Python -ErrorAction SilentlyContinue
if (-not $pyCmd) {
    $errors += "Python '$Python' not found (pass -Python <path> or activate your venv)"
} else {
    Write-Host "  python : $Python"
    & $Python -c "import torch, torchvision, timm, cv2, pandas, yaml, ptflops, tensorboard" 2>$null
    if ($LASTEXITCODE -ne 0) {
        $errors += "Missing imports (torch/torchvision/timm/cv2/pandas/yaml/ptflops/tensorboard). Run: pip install -r requirements.txt"
    } else {
        Write-Host "  imports: OK"
    }
    $gpuInfo = & $Python -c "import torch; print('cuda=' + str(torch.cuda.is_available())); print(torch.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')" 2>$null
    if ($LASTEXITCODE -eq 0 -and $gpuInfo) {
        $cudaOk = ($gpuInfo[0] -match "True")
        Write-Host "  torch  : $($gpuInfo[1])  CUDA: $($gpuInfo[0] -replace 'cuda=','')  GPU: $($gpuInfo[2])"
        if (-not $cudaOk -and -not $AllowCpu) {
            $errors += "CUDA not available - training would run on CPU. Fix the CUDA torch install, or pass -AllowCpu to override"
        }
    }
}

# --- datasets: reuse local ../data, else the HBO run's data (junction, no
# copy), else download with the same URLs as models/download-datasets.sh.
# Configs use ../data/... relative to this script, so a per-dataset junction
# ..\\data\\<dataset> -> <source>\\<dataset> makes reused data work unchanged.
function Download-File([string]$Url, [string]$Out) {
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -L --fail -o $Out $Url
        return ($LASTEXITCODE -eq 0)
    }
    Invoke-WebRequest -Uri $Url -OutFile $Out
    return (Test-Path $Out)
}

$localData = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\data"))
$candidates = @()
if ($DataDir) { $candidates += $DataDir }
if ($env:RETRAIN_DATA_DIR) { $candidates += $env:RETRAIN_DATA_DIR }
$candidates += $HboDataDir
$candidates += (Join-Path (Split-Path $PSScriptRoot -Parent) "hbo-comparison-main\hbo-comparison-main\data")

foreach ($dsName in @("cifar-10-batches-py", "D-Fire")) {
    $link = Join-Path $localData $dsName
    if (Test-Path $link) {
        Write-Host "  data   : $dsName present at $link"
        continue
    }
    $src = $null
    foreach ($cand in $candidates) {
        $p = Join-Path $cand $dsName
        if (Test-Path $p) { $src = $p; break }
    }
    if ($src) {
        New-Item -ItemType Directory -Force -Path $localData | Out-Null
        try {
            New-Item -ItemType Junction -Path $link -Target $src | Out-Null
            Write-Host "  data   : $dsName -> $src (reused from HBO run, junction, no copy)"
        } catch {
            $errors += "$dsName found at $src but junction creation at $link failed: $($_.Exception.Message)"
        }
        continue
    }
    if ($NoDownload) {
        $errors += "$dsName not found in ..\\data or any reuse candidate ($($candidates -join '; ')). Re-run without -NoDownload to fetch it, or pass -DataDir <path>"
        continue
    }
    New-Item -ItemType Directory -Force -Path $localData | Out-Null
    if ($dsName -eq "cifar-10-batches-py") {
        $tar = Join-Path $env:TEMP "cifar-10-python.tar.gz"
        Write-Host "  data   : downloading CIFAR-10 to $localData (cave.cs.toronto.edu) ..."
        if ((Download-File "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz" $tar)) {
            & tar -xf $tar -C $localData
            Remove-Item $tar -ErrorAction SilentlyContinue
        }
    } else {
        $zip = Join-Path $env:TEMP "smoke-fire-detection-yolo.zip"
        $dest = Join-Path $localData "D-Fire"
        Write-Host "  data   : downloading D-Fire (~3 GB, Kaggle sayedgamal99/smoke-fire-detection-yolo) to $dest ..."
        if ((Download-File "https://www.kaggle.com/api/v1/datasets/download/sayedgamal99/smoke-fire-detection-yolo" $zip)) {
            New-Item -ItemType Directory -Force -Path $dest | Out-Null
            Expand-Archive -Path $zip -DestinationPath $dest -Force
            Remove-Item $zip -ErrorAction SilentlyContinue
        }
    }
    if (-not (Test-Path $link)) {
        $errors += "Failed to obtain $dsName at $link - download it manually (same URLs as models/download-datasets.sh) or point -DataDir at an existing copy"
    } else {
        Write-Host "  data   : $dsName downloaded to $link"
    }
}
if (Test-Path $localData) {
    $hasTrain = Get-ChildItem (Join-Path $localData "D-Fire") -Directory -Recurse -Depth 2 -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -in @("train", "training") } | Select-Object -First 1
    if (-not $hasTrain) {
        $warnings += "D-Fire present but no train/training folder found within depth 2 of $localData\D-Fire - check the layout (loader auto-detects nesting, see README_WINDOWS.md)"
    }
}

try {
    $drive = Get-PSDrive $PWD.Drive.Name
    $freeGB = [math]::Round($drive.Free / 1GB, 1)
    Write-Host "  disk   : $freeGB GB free on $($PWD.Drive.Name):"
    if ($freeGB -lt 20) {
        $warnings += "Less than 20 GB free - 504 runs of checkpoints may not fit"
    }
} catch {
    $warnings += "Could not determine free disk space"
}

foreach ($w in $warnings) { Write-Host "  WARNING: $w" }
if ($errors.Count -gt 0) {
    Write-Host ""
    foreach ($e in $errors) { Write-Host "  ERROR: $e" }
    Write-Host ""
    Write-Host "Preflight failed - nothing was run."
    exit 1
}
Write-Host "  checks : OK`n"

# --- build run list with time weights ----------------------------------------
$runs = @()
$totalWeight = 0.0
foreach ($cfg in $cfgs) {
    $m = [regex]::Match($cfg.BaseName, "^(?<arch>deit_tiny|mobilenetv3|resnet18|ecaps)_(?<ds>cifar_10|dfire)_(?<aug>none|standard|strong)_(?<frac>[\d.]+)_(?<seed>\d+)$")
    if (-not $m.Success) {
        Write-Host "  WARNING: cannot parse $($cfg.Name) - weighting it as average"
        $weight = 1800.0
        $name = $cfg.BaseName
    } else {
        $name = "$($m.Groups['arch'].Value)_$($m.Groups['ds'].Value)"
        $frac = [double]::Parse($m.Groups['frac'].Value, [Globalization.CultureInfo]::InvariantCulture)
        $rate = $Rate["$($m.Groups['arch'].Value)|$($m.Groups['ds'].Value)"]
        # 100 epochs; per-epoch time scales ~linearly with fraction.
        # Validation overhead at small fractions makes this a rough estimate,
        # recalibrated live below.
        $weight = 100.0 * $rate * ($frac / 0.33)
    }
    $runs += @{ File = $cfg; Name = $name; Id = $cfg.BaseName; Weight = $weight }
    $totalWeight += $weight
}
$total = $runs.Count

$pending = @()
$doneCount = 0
$doneWeight = 0.0
foreach ($r in $runs) {
    if ((-not $NoSkipCompleted) -and (Test-Completed $r.Name $r.Id)) {
        $doneCount++
        $doneWeight += $r.Weight
    } else {
        $pending += $r
    }
}

Write-Host "Runs matching filter : $total"
Write-Host "Already complete     : $doneCount (skipped; -NoSkipCompleted to redo)"
Write-Host "To run now           : $($pending.Count)"
if ($pending.Count -gt 0) {
    $estTotal = $totalWeight * (1.0 - $doneWeight / $totalWeight)
    Write-Host ("Estimated time ahead : {0} (based on server timings from resultados/results-2, scaled by fraction; recalibrated live)" -f (Format-Duration $estTotal))
}
Write-Host ""

# --- run loop with progress bar + ETA -----------------------------------------
$failed = @()
$sessionDoneWeight = 0.0
$sw = [System.Diagnostics.Stopwatch]::StartNew()
Remove-Item progress.txt -ErrorAction SilentlyContinue

foreach ($r in $pending) {
    $idx = $doneCount + 1
    $pct = [math]::Min(100, [int](100.0 * $doneWeight / $totalWeight))

    $calib = 1.0
    if ($sessionDoneWeight -gt 0 -and $sw.Elapsed.TotalSeconds -gt 0) {
        $calib = $sw.Elapsed.TotalSeconds / $sessionDoneWeight
    }
    $remainingWeight = $totalWeight - $doneWeight
    $etaSeconds = $remainingWeight * $calib
    $etaText = Format-Duration $etaSeconds
    $status = "[$idx/$total] $($r.Id)  |  remaining ~$etaText  |  elapsed $(Format-Duration $sw.Elapsed.TotalSeconds)"

    Write-Progress -Activity "Retraining grid (filter: $Filter)" -Status $status `
        -PercentComplete $pct -CurrentOperation $r.Id
    Write-Host $status

    & $Python train.py -c "configs\$($r.File.Name)" -i $r.Id 2>&1 |
        Tee-Object -FilePath train_final.log -Append
    if ($LASTEXITCODE -ne 0) { $failed += $r.Id }

    $doneCount++
    $doneWeight += $r.Weight
    $sessionDoneWeight += $r.Weight

    $calib = 1.0
    if ($sessionDoneWeight -gt 0) { $calib = $sw.Elapsed.TotalSeconds / $sessionDoneWeight }
    $etaSeconds = ($totalWeight - $doneWeight) * $calib
    @("$doneCount/$total",
      "elapsed: $(Format-Duration $sw.Elapsed.TotalSeconds)",
      "remaining: $(Format-Duration $etaSeconds)",
      "current: $($r.Id)") | Out-File progress.txt
}

$sw.Stop()
Write-Progress -Activity "Retraining grid (filter: $Filter)" -Completed

Write-Host ""
Write-Host "== Summary =="
Write-Host "Completed this session : $($pending.Count - $failed.Count)"
Write-Host "Skipped (already done) : $($total - $pending.Count)"
Write-Host "Failed                 : $($failed.Count)"
Write-Host "Elapsed this session   : $(Format-Duration $sw.Elapsed.TotalSeconds)"
if ($failed) {
    $failed | ForEach-Object { Write-Host "  FAILED: $_" }
    $failed | Out-File failed.txt
    exit 1
}
Write-Host "All done."
