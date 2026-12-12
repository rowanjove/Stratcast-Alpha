param(
    [switch]$SkipWebBuild
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Push-Location $RootDir

try {
    Write-Host "[1/4] Generating Stratcast brand icon (assets\stratcast.ico)..."
    $py = Join-Path $RootDir ".venv\Scripts\python.exe"
    if (-not (Test-Path $py)) {
        $py = "python"
    }
    & $py (Join-Path $RootDir "scripts\generate_icon.py")
    if ($LASTEXITCODE -ne 0) { throw "Icon generation failed." }

    if (-not $SkipWebBuild) {
        Write-Host "[2/4] Building production frontend bundle (web\dist)..."
        Push-Location (Join-Path $RootDir "web")
        try {
            if (-not (Test-Path "node_modules")) {
                npm install
                if ($LASTEXITCODE -ne 0) { throw "npm install failed." }
            }
            npm run build
            if ($LASTEXITCODE -ne 0) { throw "Frontend production build failed." }
        } finally {
            Pop-Location
        }
    } else {
        Write-Host "[2/4] Skipping web build (-SkipWebBuild)."
    }

    Write-Host "[3/4] Compiling native Windows launcher (Stratcast.exe)..."
    $csc = @(
        "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
        "C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1

    if (-not $csc) {
        throw "Could not find .NET Framework csc.exe to compile Stratcast.exe."
    }

    $outExe = Join-Path $RootDir "Stratcast.exe"
    $srcCs = Join-Path $RootDir "launcher\StratcastLauncher.cs"
    $icoFile = Join-Path $RootDir "assets\stratcast.ico"

    & $csc /nologo /optimize+ /target:winexe /platform:anycpu /win32icon:$icoFile /out:$outExe /reference:System.dll /reference:System.Drawing.dll /reference:System.Windows.Forms.dll $srcCs
    if ($LASTEXITCODE -ne 0) { throw "csc.exe failed to compile Stratcast.exe." }

    Write-Host "[4/4] Verifying release artifacts..."
    $exeInfo = Get-Item $outExe
    $distIndex = Get-Item (Join-Path $RootDir "web\dist\index.html")
    Write-Host ("  Stratcast.exe      : {0:N1} KB" -f ($exeInfo.Length / 1KB))
    Write-Host ("  web\dist\index.html: {0:N1} KB" -f ($distIndex.Length / 1KB))
    Write-Host "Release build completed successfully."
} finally {
    Pop-Location
}
