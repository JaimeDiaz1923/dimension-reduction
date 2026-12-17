@echo off
REM Abre la interfaz grafica. Si algo falla, la ventana se queda abierta para que puedas leer el error.
cd /d "%~dp0"
where python >nul 2>&1
if %errorlevel%==0 (
    python gui.py
) else (
    py gui.py
)
if errorlevel 1 (
    echo.
    echo No se pudo abrir la interfaz. Revisa que Python este instalado y que hayas hecho: pip install -r requirements.txt
    pause
)
