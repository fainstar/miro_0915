# -----------------------------
# 設定虛擬環境 Python 路徑
$venvPython = "G:/B_code/miro_0915/.venv/Scripts/python.exe"

# 設定要執行的 Python 腳本
$pythonScript = "G:/B_code/miro_0915/scripts/daily_update_and_predict.py"

# 設定 log 檔位置
$logFile = "G:/B_code/miro_0915/scripts/daily_run.log"

# 切換到腳本所在資料夾（避免相對路徑錯誤）
Set-Location "G:/B_code/miro_0915/scripts"

# -----------------------------
# 執行 Python 程式並將輸出寫入 log
try {
    & $venvPython $pythonScript *>> $logFile
    Add-Content $logFile "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') - 執行成功"
} catch {
    Add-Content $logFile "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') - 執行失敗：$_"
}
