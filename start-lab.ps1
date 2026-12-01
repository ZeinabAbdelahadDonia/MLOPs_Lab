param(
    [switch]$Train   # also train the baseline model once the API is up
)

$ErrorActionPreference = "Stop"

function Invoke-Docker {
    # $ErrorActionPreference does not catch failing native commands, so check the exit code.
    & docker @args
    if ($LASTEXITCODE -ne 0) { throw "docker $($args -join ' ') failed (exit code $LASTEXITCODE)" }
}

Invoke-Docker info *> $null
Invoke-Docker compose up --build -d

Write-Host "Waiting for the API to become healthy..."
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        Invoke-RestMethod -Uri http://localhost:8000/health -TimeoutSec 2 | Out-Null
        $ready = $true
        break
    } catch {
        Start-Sleep -Seconds 2
    }
}
if (-not $ready) { throw "The API did not become healthy. Run: docker compose logs api" }

if ($Train) {
    Invoke-Docker compose exec api python scripts/train.py
    Invoke-RestMethod -Method Post -Uri http://localhost:8000/reload | Out-Null
    Write-Host "Baseline model trained and loaded."
} else {
    Write-Host "Next run: docker compose exec api python scripts/train.py"
    Write-Host "Then:     Invoke-RestMethod -Method Post -Uri http://localhost:8000/reload"
}

Write-Host "API docs:   http://localhost:8000/docs"
Write-Host "Prometheus: http://localhost:9090"
