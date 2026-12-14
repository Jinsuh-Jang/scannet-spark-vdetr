param(
    [Parameter(Mandatory=$true)][string]$Jdk,
    [int]$Repeat = 5,
    [switch]$Scaling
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
$entry = if ($Scaling) { 'sweep_spark.py' } else { 'benchmark_spark.py' }
python (Join-Path $PSScriptRoot $entry) --repeat $Repeat
exit $LASTEXITCODE
