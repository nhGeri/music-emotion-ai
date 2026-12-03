# A Cloud Run szolgáltatás és a feltöltött image törlése (a bemutató után), hogy ne fogyjon semmi.
#   powershell -ExecutionPolicy Bypass -File scripts/delete_cloudrun.ps1 -Project PROJEKT-AZONOSITO
param(
    [Parameter(Mandatory = $true)][string]$Project,
    [string]$Region = "europe-west1",
    [string]$Service = "music-emotion-ai"
)
$gcloud = Join-Path $env:LOCALAPPDATA "Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"
if (-not (Test-Path $gcloud)) { $gcloud = "gcloud" }
& $gcloud run services delete $Service --region $Region --project $Project --quiet
& $gcloud artifacts repositories delete mer --location $Region --project $Project --quiet
Write-Host "Törölve: a $Service szolgáltatás és a mer image-tár ($Project)."
