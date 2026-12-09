@echo off
setlocal
cd /d "%~dp0"
title Stadium CKD - AdaBoost
echo ==================================================
echo   Stadium CKD - AdaBoost  (Streamlit)
echo ==================================================

rem --- 1. cari Python yang benar-benar berfungsi
set "PY="
py -3 --version >nul 2>nul && set "PY=py -3"
if not defined PY (python --version >nul 2>nul && set "PY=python")
if not defined PY (
  for /d %%D in ("%LocalAppData%\Programs\Python\Python3*") do if exist "%%D\python.exe" set PY="%%D\python.exe"
)
if not defined PY (
  echo.
  echo [GAGAL] Python tidak ditemukan.
  echo Pasang Python 3.11 atau 3.12 dari https://www.python.org/downloads/
  echo dan CENTANG "Add python.exe to PATH" saat instalasi. Lalu jalankan file ini lagi.
  echo.
  pause
  exit /b 1
)

rem --- 2. buat lingkungan virtual (sekali saja)
if not exist ".venv\Scripts\python.exe" (
  echo Membuat lingkungan virtual .venv ...
  %PY% -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
  echo [GAGAL] Tidak bisa membuat .venv
  pause
  exit /b 1
)

rem --- 3. pasang library (sekali saja, beberapa menit)
if not exist ".venv\.terpasang" (
  echo Memasang library, mohon tunggu beberapa menit ...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo.
    echo [GAGAL] Instalasi library bermasalah. Salin pesan error di atas dan kirim ke asisten.
    echo Jika Python Anda versi 3.14, coba pasang Python 3.12 lalu hapus folder .venv dan jalankan lagi.
    pause
    exit /b 1
  )
  echo ok> ".venv\.terpasang"
)

rem --- 4. lewati pertanyaan email Streamlit
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  mkdir "%USERPROFILE%\.streamlit" >nul 2>nul
  (echo [general]& echo email = "") > "%USERPROFILE%\.streamlit\credentials.toml"
)

rem --- 5. jalankan aplikasi (browser terbuka otomatis)
echo.
echo Menjalankan aplikasi. Tutup jendela ini untuk menghentikannya.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
