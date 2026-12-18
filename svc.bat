@echo off
chcp 65001 >nul
REM ============================================================
REM  So-VITS-SVC 流水线快捷入口
REM  用法:
REM    svc.bat check    <素材路径>       素材体检
REM    svc.bat prepare <素材路径>       抽音轨/分离/切片/重采样
REM    svc.bat preprocess               特征提取 + filelist
REM    svc.bat train  [轮数]            训练主模型
REM    svc.bat train_diff [轮数]        训练扩散模型
REM    svc.bat infer  <歌曲> [选项]     歌曲换音
REM ============================================================
setlocal

REM 整合包根目录: 优先环境变量 SVC_ROOT, 其次旧版本机路径, 最后用户目录下的默认位置
if defined SVC_ROOT (
    set "SVC_HOME=%SVC_ROOT%"
) else if exist "D:\7zip" (
    set "SVC_HOME=D:\7zip"
) else (
    set "SVC_HOME=%USERPROFILE%\SoVITS-SVC"
)
set "PIPE_DIR=%~dp0"

REM 复刻 启动webui.bat 的环境 —— venv 的 base 路径已失效, 必须显式指定
set "PYTHONHOME=%SVC_HOME%\workenv\Python"
set "PYTHONPATH=%SVC_HOME%\workenv\Lib\site-packages"
set "PYTHONIOENCODING=utf-8"

"%SVC_HOME%\workenv\Python\python.exe" "%PIPE_DIR%svc_pipeline.py" %*
if errorlevel 1 (
    echo.
    echo [执行失败]
    pause
    exit /b 1
)

REM 双击运行时暂停, 避免窗口秒关
if "%SVC_NO_PAUSE%"=="" pause
endlocal
