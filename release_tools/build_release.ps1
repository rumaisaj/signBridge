# Build SignBridge_release.zip in the project root
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$ZipPath = Join-Path $ProjectRoot "SignBridge_release.zip"

$StageBase = Join-Path $env:TEMP ("signbridge_stage_" + [guid]::NewGuid().ToString("N"))
$StageRoot = Join-Path $StageBase "SignBridge"

# Exact runtime files to include (relative to project root)
$ProjectFiles = @(
    "src\__init__.py",
    "src\gui\__init__.py",
    "src\gui\app_single.py",
    "src\speech\__init__.py",
    "src\speech\speaker.py",
    "src\text_processing\__init__.py",
    "src\text_processing\sentence_builder.py",
    "src\webcam\__init__.py",
    "src\webcam\recognizer.py",
    "src\webcam\dynamic_recognizer.py",
    "src\webcam\skeleton_view.py",
    "src\webcam\sign_player.py",
    "src\preprocessing\__init__.py",
    "src\preprocessing\landmark_utils.py",
    "models\static_best_model_mirror.joblib",
    "models\static_best_model.joblib",
    "models\gru_dynamic.pt"
)

# Packaging files from release_tools\ placed at the root of SignBridge\ in the zip
$ReleaseFiles = @(
    @{ Src = "main_release.py"; Dst = "main.py" },
    @{ Src = "requirements.txt"; Dst = "requirements.txt" },
    @{ Src = "run.bat";          Dst = "run.bat" },
    @{ Src = "README.txt";       Dst = "README.txt" }
)

# Folders in datasets\custom_dynamic skipped by SignLibrary._load_words()
$SkipDynamicFolders = @("idle", "space", "clear", "done", "delete")

try {
    New-Item -ItemType Directory -Path $StageRoot -Force | Out-Null

    foreach ($rel in $ProjectFiles) {
        $src = Join-Path $ProjectRoot $rel
        if (-not (Test-Path -LiteralPath $src)) {
            throw "Missing required runtime file: $src"
        }
        $dst = Join-Path $StageRoot $rel
        $dstDir = Split-Path -Parent $dst
        if (-not (Test-Path -LiteralPath $dstDir)) {
            New-Item -ItemType Directory -Path $dstDir -Force | Out-Null
        }
        Copy-Item -LiteralPath $src -Destination $dst -Force
    }

    # Text -> Sign dynamic word clips: datasets\custom_dynamic\<Word>\*.npy
    $DynSrcRoot = Join-Path $ProjectRoot "datasets\custom_dynamic"
    if (-not (Test-Path -LiteralPath $DynSrcRoot)) {
        throw "Missing datasets\custom_dynamic directory: $DynSrcRoot"
    }
    $DynCount = 0
    foreach ($dir in (Get-ChildItem -LiteralPath $DynSrcRoot -Directory | Sort-Object Name)) {
        if ($SkipDynamicFolders -contains $dir.Name.ToLower()) {
            continue
        }
        $npyFiles = Get-ChildItem -LiteralPath $dir.FullName -Filter "*.npy" -File
        if ($npyFiles.Count -eq 0) {
            continue
        }
        $dstDir = Join-Path $StageRoot ("datasets\custom_dynamic\" + $dir.Name)
        New-Item -ItemType Directory -Path $dstDir -Force | Out-Null
        foreach ($f in $npyFiles) {
            Copy-Item -LiteralPath $f.FullName -Destination (Join-Path $dstDir $f.Name) -Force
            $DynCount++
        }
    }

    # Text -> Sign static letter recordings: datasets\custom_static\webcam\*.csv
    $StaticSrcRoot = Join-Path $ProjectRoot "datasets\custom_static\webcam"
    if (-not (Test-Path -LiteralPath $StaticSrcRoot)) {
        throw "Missing datasets\custom_static\webcam directory: $StaticSrcRoot"
    }
    $StaticDstRoot = Join-Path $StageRoot "datasets\custom_static\webcam"
    New-Item -ItemType Directory -Path $StaticDstRoot -Force | Out-Null
    $CsvFiles = Get-ChildItem -LiteralPath $StaticSrcRoot -Filter "*.csv" -File | Sort-Object Name
    foreach ($f in $CsvFiles) {
        Copy-Item -LiteralPath $f.FullName -Destination (Join-Path $StaticDstRoot $f.Name) -Force
    }

    foreach ($entry in $ReleaseFiles) {
        $src = Join-Path $ScriptDir $entry.Src
        if (-not (Test-Path -LiteralPath $src)) {
            throw "Missing release_tools file: $src"
        }
        $dst = Join-Path $StageRoot $entry.Dst
        Copy-Item -LiteralPath $src -Destination $dst -Force
    }

    if (Test-Path -LiteralPath $ZipPath) {
        Remove-Item -LiteralPath $ZipPath -Force
    }

    Compress-Archive -Path $StageRoot -DestinationPath $ZipPath -CompressionLevel Optimal

    $Included = Get-ChildItem -Path $StageRoot -Recurse -File | Sort-Object FullName
    $ZipInfo = Get-Item -LiteralPath $ZipPath
    $ZipSizeMB = [math]::Round($ZipInfo.Length / 1MB, 2)

    Write-Host ""
    Write-Host "Created: $ZipPath"
    Write-Host "Zip size: $ZipSizeMB MB ($($ZipInfo.Length) bytes)"
    Write-Host "Total files: $($Included.Count) (code/models/root: $($ProjectFiles.Count + $ReleaseFiles.Count), dynamic .npy: $DynCount, static .csv: $($CsvFiles.Count))"
}
finally {
    if (Test-Path -LiteralPath $StageBase) {
        Remove-Item -LiteralPath $StageBase -Recurse -Force -ErrorAction SilentlyContinue
    }
}
