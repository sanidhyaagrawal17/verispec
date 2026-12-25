param(
    [ValidateSet("preflight", "stage1", "stage2", "stage3", "stage4", "all")]
    [string]$Stage = "preflight",
    [int]$Limit = 0,
    [switch]$SkipDownload,
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path,
    [string]$ColabCli = "C:\AI_Tools\colab_cli_venv\bin\colab.exe"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-Step {
    param([string]$Message)
    Write-Host "[colab-pipeline] $Message" -ForegroundColor Cyan
}

function Invoke-Colab {
    param([string[]]$ArgsList)
    Write-Step ("colab " + ($ArgsList -join " "))
    & $ColabCli @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "colab command failed (exit $LASTEXITCODE): $($ArgsList -join ' ')"
    }
}

function Start-ColabWithLadder {
    param(
        [string[]]$GpuLadder,
        [string]$Label
    )
    foreach ($gpu in $GpuLadder) {
        # Note: google_colab_cli 0.8.1 client.py:97-99 omits G4/H100 from HIGH_MEM_ONLY_ACCELERATORS,
        # so NEVER pass --high-mem for G4, H100, or L4 (causes HTTP 400 on G4/H100).
        $argsList = @("new", "--gpu", $gpu)
        if ($gpu -eq "A100") {
            $argsList += "--high-mem"
        }
        Write-Step "Attempting $Label GPU runtime: $gpu ($($argsList -join ' '))"
        & $ColabCli @argsList
        if ($LASTEXITCODE -eq 0) {
            Write-Step "Acquired $gpu for $Label"
            return $gpu
        }
        Write-Warning "GPU $gpu unavailable for $Label; trying next fallback..."
    }
    throw "Failed to acquire any GPU from ladder ($($GpuLadder -join ', ')) for $Label."
}

function Upload-LightweightBundle {
    param([string]$RootPath)
    $srcPath = Join-Path $RootPath "src\verispec"
    $scriptsPath = Join-Path $RootPath "scripts\colab"
    $pyprojectPath = Join-Path $RootPath "pyproject.toml"
    $dataDir = Join-Path $RootPath "data"

    if (-not (Test-Path $srcPath)) {
        throw "Missing source path: $srcPath"
    }
    if (-not (Test-Path $scriptsPath)) {
        throw "Missing colab scripts path: $scriptsPath"
    }

    Invoke-Colab @("upload", $srcPath, "/content/verispec/src/verispec")
    Invoke-Colab @("upload", $scriptsPath, "/content/verispec/scripts/colab")
    if (Test-Path $pyprojectPath) {
        Invoke-Colab @("upload", $pyprojectPath, "/content/verispec/pyproject.toml")
    }

    if (Test-Path $dataDir) {
        $jsonlFiles = Get-ChildItem -Path $dataDir -Filter "*.jsonl" -File
        foreach ($f in $jsonlFiles) {
            Write-Step "Uploading dataset $($f.Name) ($([math]::Round($f.Length / 1MB, 2)) MB)"
            Invoke-Colab @("upload", $f.FullName, "/content/verispec/data/$($f.Name)")
        }
    } else {
        Write-Warning "Data directory not found ($dataDir); skipping JSONL uploads."
    }
}

function Download-Deliverables {
    param([string]$RootPath)
    $resultsDir = Join-Path $RootPath "results"
    $ggufOutDir = Join-Path $RootPath "artifacts\student\gguf_q4_k_m"
    New-Item -ItemType Directory -Force -Path $resultsDir | Out-Null
    New-Item -ItemType Directory -Force -Path $ggufOutDir | Out-Null

    Write-Step "Downloading results/* only..."
    Invoke-Colab @("download", "/content/verispec/results", $resultsDir)

    Write-Step "Attempting to download winning Q4_K_M GGUF (skipping if not exported)..."
    & $ColabCli "download" "/content/verispec/artifacts/student/gguf_q4_k_m" $ggufOutDir
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Q4_K_M GGUF not present on remote runtime or download skipped."
    }
}

function Run-RemoteStage {
    param(
        [string]$RemoteCommand,
        [string]$Label
    )
    Write-Step "Running remote stage [$Label] with --timeout 0"
    Invoke-Colab @("run", "--timeout", "0", $RemoteCommand)
}

if (-not (Test-Path $ColabCli)) {
    throw "Colab CLI not found at: $ColabCli"
}

$TeacherGpuLadder = @("G4", "H100", "A100", "L4")
$StudentGpuLadder = @("L4", "G4", "A100", "H100", "T4")

Write-Step "Logging Colab Compute Unit balance (pre-run)..."
& $ColabCli "usage"

if ($Stage -eq "preflight") {
    Write-Step "Preflight checks passed. ProjectRoot=$ProjectRoot ColabCli=$ColabCli"
    exit 0
}

$setupCmd = "cd /content/verispec && pip install -q -e . && pip install -q pydantic networkx pyyaml"
$limitFlag = ""
if ($Limit -gt 0) {
    $limitFlag = "--limit $Limit"
}

$runTeacher = ($Stage -eq "stage1" -or $Stage -eq "stage2" -or $Stage -eq "all")
$runStudent = ($Stage -eq "stage3" -or $Stage -eq "stage4" -or $Stage -eq "all")

if ($runTeacher) {
    try {
        $null = Start-ColabWithLadder -GpuLadder $TeacherGpuLadder -Label "Teacher ($Stage)"
        Upload-LightweightBundle -RootPath $ProjectRoot
        Run-RemoteStage -Label "setup-teacher" -RemoteCommand $setupCmd

        if ($Stage -eq "stage1" -or $Stage -eq "all") {
            Run-RemoteStage -Label "stage1" -RemoteCommand "cd /content/verispec && python scripts/colab/stage1_gemma_teacher.py --input data/train_prompts.jsonl --out-dir artifacts/stage1 $limitFlag"
        }
        if ($Stage -eq "stage2" -or $Stage -eq "all") {
            Run-RemoteStage -Label "stage2" -RemoteCommand "cd /content/verispec && python scripts/colab/stage2_qwen_escalate.py --stage1-failed artifacts/stage1/stage1_failed.jsonl --stage1-verified artifacts/stage1/stage1_verified.jsonl --out-dir artifacts/stage2 $limitFlag"
        }
        if (-not $SkipDownload -and $Stage -ne "all") {
            Invoke-Colab @("download", "/content/verispec/artifacts/stage2", (Join-Path $ProjectRoot "artifacts\stage2"))
        }
    } finally {
        Write-Step "Ensuring Teacher Colab runtime is stopped..."
        & $ColabCli "stop"
        & $ColabCli "usage"
    }
}

if ($runStudent) {
    try {
        $null = Start-ColabWithLadder -GpuLadder $StudentGpuLadder -Label "Student ($Stage)"
        Upload-LightweightBundle -RootPath $ProjectRoot
        Run-RemoteStage -Label "setup-student" -RemoteCommand ($setupCmd + " && pip install -q unsloth trl peft datasets")

        if ($Stage -eq "stage3" -or $Stage -eq "all") {
            $localStage2 = Join-Path $ProjectRoot "artifacts\stage2"
            if ((Test-Path $localStage2) -and $Stage -eq "stage3") {
                Invoke-Colab @("upload", $localStage2, "/content/verispec/artifacts/stage2")
            }
            Run-RemoteStage -Label "stage3" -RemoteCommand "cd /content/verispec && python scripts/colab/stage3_train_gemma4_e4b.py --sft artifacts/stage2/sft_dataset.jsonl --dpo artifacts/stage2/dpo_pairs.jsonl --out-dir artifacts/student --export-gguf"
        }
        if ($Stage -eq "stage4" -or $Stage -eq "all") {
            Run-RemoteStage -Label "stage4" -RemoteCommand "cd /content/verispec && python scripts/colab/stage4_eval_colab.py --bench data/verispec_bench.jsonl --base-model google/gemma-4-E4B-it --student-adapter artifacts/student/lora --out-dir results $limitFlag"
        }
        if (-not $SkipDownload) {
            Download-Deliverables -RootPath $ProjectRoot
        }
    } finally {
        Write-Step "Ensuring Student Colab runtime is stopped..."
        & $ColabCli "stop"
        & $ColabCli "usage"
    }
}

Write-Step "Pipeline finished for stage: $Stage"
