# A telefonos YouTube-letöltéshez szükséges Java-könyvtárak letöltése a libs/ mappába.
# NewPipeExtractor (GPL-3.0) és függőségei; a build_apk.ps1 ezeket fordítja bele az APK-ba.
#   powershell -ExecutionPolicy Bypass -File mobile/android/fetch_libs.ps1
$ErrorActionPreference = "Stop"
$libs = Join-Path $PSScriptRoot "libs"
New-Item -ItemType Directory -Force $libs | Out-Null
$nanojson = "e9d656ddb49a412a5a0a5d5ef20ca7ef09549996"
$jars = @{
    "newpipe-extractor-v0.27.1.jar" = "https://jitpack.io/com/github/teamnewpipe/NewPipeExtractor/v0.27.1/NewPipeExtractor-v0.27.1.jar"
    "nanojson.jar"                  = "https://jitpack.io/com/github/TeamNewPipe/nanojson/$nanojson/nanojson-$nanojson.jar"
    "jsoup-1.24.1.jar"              = "https://repo1.maven.org/maven2/org/jsoup/jsoup/1.24.1/jsoup-1.24.1.jar"
    "rhino-1.8.1.jar"               = "https://repo1.maven.org/maven2/org/mozilla/rhino/1.8.1/rhino-1.8.1.jar"
    "rhino-engine-1.8.1.jar"        = "https://repo1.maven.org/maven2/org/mozilla/rhino-engine/1.8.1/rhino-engine-1.8.1.jar"
    "protobuf-javalite-4.36.2.jar"  = "https://repo1.maven.org/maven2/com/google/protobuf/protobuf-javalite/4.36.2/protobuf-javalite-4.36.2.jar"
    "jsr305-3.0.2.jar"              = "https://repo1.maven.org/maven2/com/google/code/findbugs/jsr305/3.0.2/jsr305-3.0.2.jar"
}
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
foreach ($name in $jars.Keys) {
    $target = Join-Path $libs $name
    if (-not (Test-Path $target)) {
        Write-Host "Letöltés: $name"
        Invoke-WebRequest -Uri $jars[$name] -OutFile $target -UseBasicParsing
    }
}
Get-ChildItem $libs -Filter *.jar | ForEach-Object { "{0,-34} {1,8:N0} KB" -f $_.Name, ($_.Length / 1KB) }
