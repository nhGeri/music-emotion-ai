# A webalkalmazás közzététele Google Cloud Runon (a Dockerfile image-e, CPU-n).
#
# Előfeltétel (egyszer): Google Cloud fiók számlázással, Docker Desktop fut, és bejelentkezés:
#   gcloud auth login
#
# Használat (a repó gyökeréből):
#   powershell -ExecutionPolicy Bypass -File scripts/deploy_cloudrun.ps1 -Project PROJEKT-AZONOSITO
#
# Költség: Cloud Run ingyenes havi keret (kb. 25 óra aktív használat 2 vCPU / 4 GB mellett);
# ha senki nem használja, 0 példány fut. Legfeljebb 1 példány, egy kapcsolat legfeljebb 1 óra.
# gen2 környezet: a MERT-es elemzés ebben ~1,5× gyorsabb, mint a gen1 (gVisor) homokozóban; az ára ugyanaz.
# Leállítás és törlés: scripts/delete_cloudrun.ps1
param(
    [Parameter(Mandatory = $true)][string]$Project,
    [string]$Region = "europe-west1",
    [string]$Service = "music-emotion-ai",
    [int]$BudgetUsd = 5
)
# A natív parancsok (gcloud, docker) hibáit a kilépési kód jelzi; a PowerShell 5.1 a stderr-t
# különben végzetes hibának venné (pl. a még nem létező image-tár ellenőrzésénél)
$ErrorActionPreference = "Continue"
$root = Split-Path $PSScriptRoot -Parent
$gcloud = Join-Path $env:LOCALAPPDATA "Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"
if (Test-Path $gcloud) {
    # a docker push a gcloud mappájában lévő docker-credential-gcloud segédet hívja
    $env:PATH = (Split-Path $gcloud) + ";" + $env:PATH
} else { $gcloud = "gcloud" }

function Invoke-Checked([string]$exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "$exe $($arguments[0]) hibával állt le ($LASTEXITCODE)" }
}

Write-Host "== 1. Projekt és szolgáltatások ==" -ForegroundColor Cyan
Invoke-Checked $gcloud @("config", "set", "project", $Project)
Invoke-Checked $gcloud @("services", "enable", "run.googleapis.com", "artifactregistry.googleapis.com", "billingbudgets.googleapis.com", "cloudbilling.googleapis.com")
& $gcloud artifacts repositories describe mer --location $Region *> $null
if ($LASTEXITCODE -ne 0) {
    Invoke-Checked $gcloud @("artifacts", "repositories", "create", "mer", "--repository-format=docker", "--location=$Region",
        "--description=Music Emotion AI")
}
Invoke-Checked $gcloud @("auth", "configure-docker", "$Region-docker.pkg.dev", "--quiet")

# A Cloud Run címe előre ismert: https://SZOLGALTATAS-PROJEKTSZAM.REGIO.run.app
$number = (& $gcloud projects describe $Project --format "value(projectNumber)").Trim()
$url = "https://$Service-$number.$Region.run.app"
Write-Host "Az app címe lesz: $url"

Write-Host "== 2. Android APK ezzel a címmel ==" -ForegroundColor Cyan
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "mobile\android\build_apk.ps1") -ServerUrl $url
if ($LASTEXITCODE -ne 0) { throw "Az APK építése nem sikerült" }

Write-Host "== 3. Image építése és feltöltése ==" -ForegroundColor Cyan
$image = "$Region-docker.pkg.dev/$Project/mer/app:latest"
Invoke-Checked "docker" @("build", "-t", $image, $root)
Invoke-Checked "docker" @("push", $image)

Write-Host "== 4. Cloud Run szolgáltatás ==" -ForegroundColor Cyan
Invoke-Checked $gcloud @("run", "deploy", $Service, "--image=$image", "--region=$Region", "--port=7860",
    "--cpu=2", "--memory=4Gi", "--min-instances=0", "--max-instances=1", "--concurrency=20",
    "--timeout=3600", "--session-affinity", "--cpu-boost", "--execution-environment=gen2",
    "--allow-unauthenticated", "--quiet")

Write-Host "== 5. Költségriasztás ($BudgetUsd USD) ==" -ForegroundColor Cyan
try {
    $billing = (& $gcloud billing projects describe $Project --format "value(billingAccountName)").Trim() -replace "^billingAccounts/", ""
    $existing = & $gcloud billing budgets list --billing-account $billing --format "value(displayName)" 2>$null
    if ($existing -notcontains "Music Emotion AI") {
        Invoke-Checked $gcloud @("billing", "budgets", "create", "--billing-account=$billing", "--display-name=Music Emotion AI",
            "--budget-amount=${BudgetUsd}USD", "--threshold-rule=percent=0.5", "--threshold-rule=percent=0.9", "--threshold-rule=percent=1.0")
    }
    Write-Host "Riasztás e-mailben 50%, 90% és 100%-nál."
} catch {
    Write-Warning "A költségriasztást nem sikerült beállítani: $_ (a konzolban: Billing → Budgets & alerts)"
}

Write-Host ""
Write-Host "Kész. Az app: $url" -ForegroundColor Green
Write-Host "Az APK a weboldal aljáról tölthető le (és: mobile\android\build\MusicEmotionAI.apk)."
