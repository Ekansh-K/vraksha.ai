param(
    [Parameter(Mandatory)]
    [string]$DeviceSerial,

    [Parameter(Mandatory)]
    [string[]]$TesterName,

    [ValidateRange(1, 24)]
    [int]$Hours = 4,

    [string]$ModelDirectory = "scratch/vriksha-research/models",
    [string]$ImageName = "vriksha-photo-api:research-local",
    [string]$DetectorPath = "scratch/tomato-leaf-prototype/matched-development/tomato-leaf-ssdlite.pt",

    [Parameter(Mandatory)]
    [ValidatePattern('^[a-f0-9]{64}$')]
    [string]$ModelSHA256
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$repo = Split-Path $PSScriptRoot
$adb = Join-Path $env:ANDROID_HOME 'platform-tools/adb.exe'
$models = (Resolve-Path -LiteralPath (Join-Path $repo $ModelDirectory)).Path
$photoBundle = (Resolve-Path -LiteralPath (Join-Path $repo 'scratch/dinov3-pilot')).Path
$detector = (Resolve-Path -LiteralPath (Join-Path $repo $DetectorPath)).Path
$actual = (Get-FileHash -LiteralPath (Join-Path $models 'models.json')).Hash.ToLowerInvariant()
if ($actual -ne $ModelSHA256) { throw 'The model manifest does not match the release SHA-256.' }
$previousReverse = & $adb -s $DeviceSerial reverse --list |
    Select-String '(?:^|\s)tcp:8877\s+(\S+)$'
if ($previousReverse -and $previousReverse.Matches.Groups[1].Value -ne 'tcp:8877') {
    throw 'This device already maps port 8877 to a different service.'
}
$setupReverse = !$previousReverse
$expires = [DateTimeOffset]::UtcNow.AddHours($Hours).ToUnixTimeSeconds()
$digests = @{}
$priorDigests = [Environment]::GetEnvironmentVariable('VRIKSHA_RESEARCH_TOKEN_DIGESTS')

try {
    if ($setupReverse) { & $adb -s $DeviceSerial reverse tcp:8877 tcp:8877 }
    foreach ($name in $TesterName) {
        $clear = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32)).ToLowerInvariant()
        $digest = [Security.Cryptography.SHA256]::HashData([Text.Encoding]::ASCII.GetBytes($clear))
        $digests[[Convert]::ToHexString($digest).ToLowerInvariant()] = $expires
        Write-Host "Research access code for $name"
        Write-Host $clear
        Remove-Variable clear
    }
    Write-Host "Codes expire in $Hours hours. Stop the server with Ctrl+C to revoke them."
    $env:VRIKSHA_RESEARCH_TOKEN_DIGESTS = $digests | ConvertTo-Json -Compress
    docker run --rm -it --name vriksha-research --cpus 2 --memory 4g `
        --publish 127.0.0.1:8877:8765 --env VRIKSHA_RESEARCH_TOKEN_DIGESTS --env HF_HUB_OFFLINE=1 `
        --env HF_HOME=/tmp/huggingface --env OPENBLAS_NUM_THREADS=1 `
        --mount "type=bind,source=$models,target=/research,readonly" `
        --mount "type=bind,source=$photoBundle,target=/photo-pilot,readonly" `
        --mount "type=bind,source=$detector,target=/leaf-detector.pt,readonly" `
        $ImageName --model dinov3-small --bundle /photo-pilot/dinov3-small.pt `
        --research-manifest /research/models.json --research-sha256 $ModelSHA256 --research-detector /leaf-detector.pt
} finally {
    [Environment]::SetEnvironmentVariable('VRIKSHA_RESEARCH_TOKEN_DIGESTS', $priorDigests)
    if ($setupReverse) { & $adb -s $DeviceSerial reverse --remove tcp:8877 }
}
