# NewsGuard Fact-Checking Dashboard Launcher (Powershell)
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "           NEWSGUARD MULTIMODAL FACT-CHECKING SYSTEM (PORT 7860)" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "Starting local application server..." -ForegroundColor Yellow

$pyCmd = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $pyCmd = "py"
    & py -3.12 -m ng.app @args
} elseif (Test-Path "C:\Users\hp\AppData\Local\Programs\Python\Python312\python.exe") {
    & "C:\Users\hp\AppData\Local\Programs\Python\Python312\python.exe" -m ng.app @args
} else {
    & python -m ng.app @args
}
