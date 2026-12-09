param(
    [string]$Arch = "native"
)
$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $scriptDir
$outDir = Join-Path $repoRoot "target\cuda"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# Auto-import MSVC x64 environment if cl.exe is not in PATH
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vsPath) {
            $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $vcvars) {
                $envDump = cmd /c "`"$vcvars`" >nul && set"
                foreach ($line in $envDump) {
                    if ($line -match "^([^=]+)=(.*)$") {
                        [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
                    }
                }
            }
        }
    }
}

$nvccFlags = @("-O3", "-std=c++17", "-arch=$Arch", "--use_fast_math", "-Xcompiler", "/utf-8,/Zc:preprocessor")
$src = Join-Path $scriptDir "ctok_cuda.cu"

Write-Host "[CTOK-CUDA] Building shared library -> $outDir\ctok_cuda.dll"
nvcc @nvccFlags --shared -DCTOK_CUDA_EXPORTS -o (Join-Path $outDir "ctok_cuda.dll") $src
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[CTOK-CUDA] Building CLI benchmark -> $outDir\ctok_cuda_bench.exe"
nvcc @nvccFlags -DCTOK_CUDA_MAIN -o (Join-Path $outDir "ctok_cuda_bench.exe") $src
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[CTOK-CUDA] Done."
