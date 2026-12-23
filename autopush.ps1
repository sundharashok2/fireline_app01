
$branch = "main"

Write-Host "Git Auto Push Started..." -ForegroundColor Green

while ($true) {
    git add -A

    if (-not (git diff --cached --quiet)) {
        $time = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        git commit -m "Auto update: $time"

        if ($LASTEXITCODE -eq 0) {
            git push origin $branch
        }
    }

    Start-Sleep -Seconds 10
}
