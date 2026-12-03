# Az Android app (WebView-keret) építése Gradle nélkül, az Android SDK eszközeivel.
# Használat (a repó gyökeréből):
#   powershell -File mobile/android/build_apk.ps1 -ServerUrl https://FELHASZNALO-music-emotion-ai.hf.space
# Kimenet: mobile/android/build/MusicEmotionAI.apk, és egy másolat az app/assets mappába
# (onnan tölthető le a weboldalról).
param(
    [string]$ServerUrl = "",
    [string]$Sdk = "$env:LOCALAPPDATA\Android\Sdk",
    [string]$BuildTools = "35.0.0",
    [string]$Platform = "android-35",
    [string]$Jdk = "C:\Program Files\Android\Android Studio\jbr",
    [string]$Keystore = "$env:USERPROFILE\.android\debug.keystore"
)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$bt = Join-Path $Sdk "build-tools\$BuildTools"
$jar = Join-Path $Sdk "platforms\$Platform\android.jar"
$env:JAVA_HOME = $Jdk
$env:PATH = "$Jdk\bin;$env:PATH"
$out = Join-Path $root "build"

function Invoke-Tool([string]$exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "$exe hibával állt le ($LASTEXITCODE)" }
}

if ($ServerUrl) {
    $strings = Join-Path $root "res\values\strings.xml"
    $xml = Get-Content $strings -Raw -Encoding UTF8
    $xml = $xml -replace '(<string name="server_url"[^>]*>)[^<]*(</string>)', "`${1}$ServerUrl`${2}"
    [IO.File]::WriteAllText($strings, $xml, (New-Object Text.UTF8Encoding $false))
}
Write-Host "Szerver címe:" ([xml](Get-Content (Join-Path $root "res\values\strings.xml") -Encoding UTF8)).resources.string.'#text'

if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force "$out\gen", "$out\classes", "$out\dex" | Out-Null

# 1. Erőforrások és manifest
Invoke-Tool "$bt\aapt2.exe" @("compile", "--dir", "$root\res", "-o", "$out\res.zip")
Invoke-Tool "$bt\aapt2.exe" @("link", "-o", "$out\unaligned.apk", "-I", $jar, "--manifest", "$root\AndroidManifest.xml",
    "--java", "$out\gen", "--min-sdk-version", "26", "--target-sdk-version", "35", "$out\res.zip")

# 2. Java → class → dex (a YouTube-letöltő könyvtárai a libs/ mappából: fetch_libs.ps1)
$libJars = @(Get-ChildItem "$root\libs" -Filter *.jar -ErrorAction SilentlyContinue | ForEach-Object FullName)
if ($libJars.Count -eq 0) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "fetch_libs.ps1")
    $libJars = @(Get-ChildItem "$root\libs" -Filter *.jar | ForEach-Object FullName)
}
$classpath = (@($jar) + $libJars) -join ";"
$sources = @(Get-ChildItem -Recurse "$root\src", "$out\gen" -Filter *.java | ForEach-Object FullName)
Invoke-Tool "javac" (@("--release", "11", "-encoding", "UTF-8", "-classpath", $classpath, "-d", "$out\classes") + $sources)
$classes = @(Get-ChildItem -Recurse "$out\classes" -Filter *.class | ForEach-Object FullName)
# A jsr305 csak fordításkor kell (annotációk); a többi könyvtár bekerül az APK-ba
$runtimeJars = @($libJars | Where-Object { $_ -notmatch "jsr305" })
Invoke-Tool "$bt\d8.bat" (@("--release", "--min-api", "26", "--lib", $jar, "--output", "$out\dex") + $classes + $runtimeJars)

# 3. A dex hozzáadása (a meglévő bejegyzések tömörítése marad: a resources.arsc tömörítetlen kell legyen)
Copy-Item "$out\unaligned.apk" "$out\with_dex.apk"
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::Open("$out\with_dex.apk", "Update")
# a könyvtárak miatt több dex-fájl lehet (classes.dex, classes2.dex, …)
foreach ($dex in Get-ChildItem "$out\dex" -Filter "classes*.dex") {
    [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $dex.FullName, $dex.Name) | Out-Null
}
$zip.Dispose()

# 4. Igazítás és aláírás (debug kulcs: így a korábbi telepítés fölé frissíthető)
Invoke-Tool "$bt\zipalign.exe" @("-f", "-p", "4", "$out\with_dex.apk", "$out\aligned.apk")
Invoke-Tool "$bt\apksigner.bat" @("sign", "--ks", $Keystore, "--ks-pass", "pass:android", "--key-pass", "pass:android",
    "--out", "$out\MusicEmotionAI.apk", "$out\aligned.apk")
Invoke-Tool "$bt\apksigner.bat" @("verify", "$out\MusicEmotionAI.apk")

$assets = Join-Path $root "..\..\app\assets"
New-Item -ItemType Directory -Force $assets | Out-Null
Copy-Item "$out\MusicEmotionAI.apk" (Join-Path $assets "MusicEmotionAI.apk") -Force
Write-Host "Kész: $out\MusicEmotionAI.apk (másolat: app\assets\MusicEmotionAI.apk)"
