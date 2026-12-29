# Helper script to configure ADB USB port forwarding + PC UDP bridge for Physical Car #2 (M11.2)
# Prerequisites:
#   1. Connect Android phone to Car #2 WiFi (172.16.11.1) and plug into PC via USB (USB Debugging ON).
#   2. In Termux on the phone, run:
#        python android_car_relay.py phone
#   3. Run this PowerShell script on Windows PC, then launch Car #2 client:
#        py -m src.race.car_client --car-id 2 --source real --car-ip 127.0.0.1 --rtsp-url rtsp://127.0.0.1:8554/live/ch00_1 --rtsp-transport tcp --udp-port 23459 --race-mode

Write-Host "[ADB] Forwarding RTSP (tcp:8554) and UDP-control bridge (tcp:23460) over USB..." -ForegroundColor Cyan
adb forward tcp:8554 tcp:8554
adb forward tcp:23460 tcp:23460
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] adb forward failed. Verify Android device is connected with USB Debugging enabled." -ForegroundColor Red
    exit 1
}
Write-Host "[PC Relay] Starting local UDP :23459 -> USB TCP :23460 bridge..." -ForegroundColor Green
py tools/android_car_relay.py pc --udp-listen 23459 --tcp-bridge-port 23460
