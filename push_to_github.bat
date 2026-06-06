@echo off
cd /d "%~dp0"

echo ===================================================
echo   Force Pushing Flipkart Hackathon Repo to GitHub
echo ===================================================
echo.

:: Stage all files
echo [1/3] Staging files...
git add .

:: Commit files
echo.
echo [2/3] Committing files...
git commit -m "Flipkart Hackathon Latest solution 70s"

:: Check remote origin, add if missing
git remote get-url origin >nul 2>nul
if %errorlevel% neq 0 (
    git remote add origin https://github.com/Sunder2002/Flipkart_Gridlock.git
)

:: Force push to overwrite the remote LICENSE file
echo.
echo [3/3] Force pushing to GitHub...
git branch -M main
git push -u origin main --force

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Push failed. Please check your internet connection or GitHub credentials.
) else (
    echo.
    echo [SUCCESS] Repository successfully pushed to GitHub!
)

echo.
echo Press any key to exit...
pause >nul
