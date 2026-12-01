<#
  Copyright 2026 Leica-Style NPU Runtime Contributors
  Licensed under the Apache License, Version 2.0

  Cross-compile tools/npuprobe/npu_probe.c into an AArch64 PIE executable disguised as
  `libnpuprobe_exec.so` so Android extracts/maps it inside `nativeLibraryDir`.

  Prerequisites:
    Set $env:ANDROID_NDK_HOME to your Android NDK root (r26+ recommended).

  Usage:
    pwsh -NoProfile -File tools/npuprobe/build_npuprobe.ps1 [-ApiLevel 28] [-PageSize16K]
#>
param(
    [int]$ApiLevel = 28,
    [switch]$PageSize16K
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

$ndk = $env:ANDROID_NDK_HOME
if (-not $ndk) { $ndk = $env:NDK_HOME }
if (-not $ndk -or -not (Test-Path $ndk)) {
    throw "ANDROID_NDK_HOME is not set or does not exist. Please set `$env:ANDROID_NDK_HOME to your Android NDK directory."
}

$prebuilt = Join-Path $ndk 'toolchains\llvm\prebuilt\windows-x86_64\bin'
$cc = Join-Path $prebuilt 'clang.exe'
$readelf = Join-Path $prebuilt 'llvm-readelf.exe'
if (-not (Test-Path $cc)) { throw "clang not found at $cc" }

$outd = Join-Path $here 'out'
New-Item -ItemType Directory -Force -Path $outd | Out-Null

$target = "--target=aarch64-linux-android$ApiLevel"
$out = Join-Path $outd 'libnpuprobe_exec.so'
$argv = @(
    $target,
    '-O2', '-fPIE', '-pie', '-Wall', '-Wextra', '-fno-omit-frame-pointer'
)
if ($PageSize16K) {
    $argv += '-Wl,-z,max-page-size=16384'
}
$argv += @(
    '-o', $out,
    (Join-Path $here 'npu_probe.c'),
    '-llog', '-ldl', '-lm'
)

& $cc @argv
if ($LASTEXITCODE -ne 0) { throw "compile failed ($LASTEXITCODE)" }

$sha = (Get-FileHash $out -Algorithm SHA256).Hash.ToLower()
Write-Host ("OUT {0}  {1} bytes  sha256={2}" -f $out, (Get-Item $out).Length, $sha)

if (Test-Path $readelf) {
    $elf = & $readelf -h -l $out 2>&1
    $isPie = ($elf | Select-String -Pattern 'Type:\s+DYN' -Quiet)
    $hasInt = ($elf | Select-String -Pattern 'interpreter|/system/bin/linker64' -Quiet)
    Write-Host ("  PIE(DYN)={0}  INTERP={1}" -f $isPie, $hasInt)
    if (-not ($isPie -and $hasInt)) {
        throw "Output binary is not an executable PIE (DYN + PT_INTERP required)"
    }
}
