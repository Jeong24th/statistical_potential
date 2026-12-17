param([int]$Workers=6,[int]$First=0,[int]$Stop=27,[int]$Count=45000,[string]$OutputDir="dd")
$ErrorActionPreference='Stop'
Add-Type -Path (Join-Path $PSScriptRoot 'S3Kernel.cs') -CompilerOptions '/optimize+'
[S3Kernel]::Run($PSScriptRoot,$Workers,$First,$Stop,$Count,$OutputDir)
