param(
    [Parameter(Mandatory = $true)]
    [string]$Port,

    [Parameter(Mandatory = $true)]
    [string]$InputFile,

    [int]$BaudRate = 115200,

    [int]$ReadTimeoutMs = 3000,

    [int]$InterLineDelayMs = 2
)

$sp = New-Object System.IO.Ports.SerialPort $Port, $BaudRate, 'None', 8, 'One'
$sp.NewLine = "`n"
$sp.ReadTimeout = 250
$sp.WriteTimeout = 2000

try {
    $sp.Open()
    Start-Sleep -Milliseconds 300
    $sp.DiscardInBuffer()
    $sp.DiscardOutBuffer()

    $sp.WriteLine("reset")
    Start-Sleep -Milliseconds 200
    while ($sp.BytesToRead -gt 0) {
        [void]$sp.ReadExisting()
        Start-Sleep -Milliseconds 50
    }

    Get-Content -LiteralPath $InputFile | ForEach-Object {
        $sp.WriteLine($_)
        if ($InterLineDelayMs -gt 0) {
            Start-Sleep -Milliseconds $InterLineDelayMs
        }
        
    }

    $deadline = (Get-Date).AddMilliseconds($ReadTimeoutMs)
    $response = ""
    while ((Get-Date) -lt $deadline) {
        if ($sp.BytesToRead -gt 0) {
            $response += $sp.ReadExisting()
            if ($response -match "Predicted class:") {
                Start-Sleep -Milliseconds 300
                if ($sp.BytesToRead -gt 0) {
                    $response += $sp.ReadExisting()
                }
                break
            }
        }
        Start-Sleep -Milliseconds 50
    }

    Write-Output $response
}
finally {
    if ($sp.IsOpen) {
        $sp.Close()
    }
}
