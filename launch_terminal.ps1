$ErrorActionPreference = "SilentlyContinue"
$ProjectDir = "C:\Users\yezif\.gemini\antigravity\scratch\us-stock-intel"
$PythonExe = Join-Path $ProjectDir ".venv\Scripts\python.exe"
$Url = "http://127.0.0.1:8501"

function Test-DashboardPort {
    try {
        $tcp = New-Object System.Net.Sockets.TcpClient
        $iar = $tcp.BeginConnect("127.0.0.1", 8501, $null, $null)
        $connected = $iar.AsyncWaitHandle.WaitOne(400, $false)
        if ($connected -and $tcp.Connected) {
            $tcp.EndConnect($iar)
            $tcp.Close()
            return $true
        }
        $tcp.Close()
        return $false
    } catch {
        return $false
    }
}

if (-not (Test-DashboardPort)) {
    Start-Process -FilePath $PythonExe `
        -ArgumentList "-m", "streamlit", "run", "dashboard\app.py", "--server.port", "8501", "--server.headless", "true", "--server.address", "127.0.0.1" `
        -WorkingDirectory $ProjectDir `
        -WindowStyle Hidden

    # Wait up to 20 seconds for Streamlit server to become ready
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 500
        if (Test-DashboardPort) {
            break
        }
    }
}

Start-Process $Url
