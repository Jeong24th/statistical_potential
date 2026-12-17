param([int]$Workers=6,[int]$First=0,[int]$Stop=27,[int]$Count=45000,[string]$OutputDir="quad")
$ErrorActionPreference='Stop'
Add-Type -Path (Join-Path $PSScriptRoot 'S3Quad.cs') -CompilerOptions '/optimize+'
[S3Quad]::Run($PSScriptRoot,$Workers,$First,$Stop,$Count,$OutputDir)
