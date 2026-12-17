param([int]$Workers=6,[int]$First=0,[int]$Stop=27,[int]$Count=45000,[string]$OutputDir="chol")
$ErrorActionPreference='Stop'
Add-Type -Path (Join-Path $PSScriptRoot 'S3Cholesky.cs') -CompilerOptions '/optimize+'
[S3Cholesky]::Run($PSScriptRoot,$Workers,$First,$Stop,$Count,$OutputDir)
