# Holds the PC awake while ATANOR training runs are alive (no setting is changed; the hold ends when this script exits).
# It exits by itself once no python process running a tools.* module has been seen for 10 minutes.
#   powershell -ExecutionPolicy Bypass -File tools/keep_awake.ps1
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
$ES_CONTINUOUS = [uint32]"0x80000000"; $ES_SYSTEM_REQUIRED = [uint32]1
$idle = 0
while ($idle -lt 20) {
    [void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
    $n = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'tools[\./\\](core_c0|s5_room_core|core_s4|core_s2_read|s5_probes|bench)' }).Count
    if ($n -gt 0) { $idle = 0 } else { $idle++ }
    Start-Sleep -Seconds 30
}
[void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS)
Write-Output "keep_awake: no training run for 10 minutes, released $(Get-Date -Format HH:mm)"
