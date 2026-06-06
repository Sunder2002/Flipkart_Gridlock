@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ===================================================
echo   Push Flipkart Hackathon Repo to GitHub
echo ===================================================
echo.

:: Check if git is installed
where git >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Git is not installed or not in your PATH.
    echo Please install Git from https://git-scm.com/ and try again.
    goto end
)

:: Initialize Git if not already done
if not exist .git (
    echo [1/4] Initializing Git repository...
    git init
    if errorlevel 1 (
        echo [ERROR] Failed to initialize git repository.
        goto end
    )
) else (
    echo [1/4] Git repository already initialized.
)

:: Stage files
echo.
echo [2/4] Staging files...
git add .
if errorlevel 1 (
    echo [ERROR] Failed to stage files.
    goto end
)
echo Files staged successfully.

:: Prompt for commit message
echo.
set /p commit_msg="Enter commit message [Default: Initial commit of Flipkart Hackathon solution]: "
if "%commit_msg%"=="" (
    set commit_msg=Initial commit of Flipkart Hackathon solution
)

:: Commit
echo.
echo [3/4] Committing files...
git commit -m "%commit_msg%"
if errorlevel 1 (
    echo [WARNING] Nothing new to commit or commit failed.
)

:: Check remote origin
git remote get-url origin >nul 2>nul
if %errorlevel% neq 0 (
    echo.
    echo No remote origin detected.
    set /p repo_url="Enter your GitHub repository URL (e.g., https://github.com/username/repo.git): "
    if "!repo_url!"=="" (
        echo [ERROR] GitHub repository URL is required.
        goto end
    )
    git remote add origin !repo_url!
    if errorlevel 1 (
        echo [ERROR] Failed to add remote origin.
        goto end
    )
) else (
    echo.
    echo Remote origin already exists:
    git remote get-url origin
)

:: Set default branch and push
echo.
echo [4/4] Pushing to GitHub...
git branch -M main
git push -u origin main
if errorlevel 1 (
    echo.
    echo [ERROR] Push failed. 
    echo Please ensure you have created the repository on GitHub and have correct permissions/credentials.
) else (
    echo.
    echo [SUCCESS] Repository successfully pushed to GitHub!
)

:end
echo.
echo Press any key to exit...
pause >nul
