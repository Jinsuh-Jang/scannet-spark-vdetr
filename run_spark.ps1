param(
    [Parameter(Mandatory=$true)][string]$Jdk,
    [int]$Repeat = 3,
    [switch]$FullSweep
)
$ErrorActionPreference = 'Stop'
$env:JAVA_HOME = (Resolve-Path -LiteralPath $Jdk).Path
if (!(Test-Path (Join-Path $env:JAVA_HOME 'bin\javac.exe'))) { throw 'Choose a JDK with javac.' }
$target = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'runtime_pkgs\pyspark')).Path
$alias = Join-Path $env:LOCALAPPDATA 'ScanNetDensitySpark358'
if (!(Test-Path -LiteralPath $alias)) { New-Item -ItemType Junction -Path $alias -Target $target | Out-Null }
$link = Get-Item -LiteralPath $alias
if ($link.Target -notcontains $target) { throw "Unexpected Spark alias target at $alias" }
$env:SPARK_HOME = $alias
$env:PYTHONUTF8 = '1'
$options = @('--repeat', $Repeat)
if (!$FullSweep) { $options += '--report-only' }
python (Join-Path $PSScriptRoot 'sweep_spark.py') @options
exit $LASTEXITCODE
