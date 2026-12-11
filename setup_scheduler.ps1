$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = (Get-Command python).Source
$SyncScript = Join-Path $ProjectDir "sync_bookmarks.py"

Write-Host "Registering 10-minute Twitter Bookmark Sync task..." -ForegroundColor Cyan

$SyncAction = New-ScheduledTaskAction `
    -Execute $PythonExe `
    -Argument "`"$SyncScript`"" `
    -WorkingDirectory $ProjectDir

$SyncTrigger = New-ScheduledTaskTrigger `
    -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes 10) `
    -RepetitionDuration (New-TimeSpan -Days 3650)

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName "TwitterBookmarkRAG_Sync" `
    -Action $SyncAction `
    -Trigger $SyncTrigger `
    -Settings $Settings `
    -Description "Syncs X/Twitter bookmarks into Neon Postgres RAG DB every 10 minutes" `
    -Force | Out-Null

Write-Host "Registering daily 9:00 AM Telegram Reminder Digest task..." -ForegroundColor Cyan

$DigestAction = New-ScheduledTaskAction `
    -Execute $PythonExe `
    -Argument "`"$SyncScript`" --digest" `
    -WorkingDirectory $ProjectDir

$DigestTrigger = New-ScheduledTaskTrigger -Daily -At 9:00AM

Register-ScheduledTask `
    -TaskName "TwitterBookmarkRAG_DailyDigest" `
    -Action $DigestAction `
    -Trigger $DigestTrigger `
    -Settings $Settings `
    -Description "Sends Vijay a daily 9 AM Telegram digest of pending freebie bookmarks" `
    -Force | Out-Null

Write-Host "Done! Scheduled tasks created:" -ForegroundColor Green
Write-Host " - TwitterBookmarkRAG_Sync (every 10 minutes)"
Write-Host " - TwitterBookmarkRAG_DailyDigest (daily at 9:00 AM)"
