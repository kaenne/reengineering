@echo off
REM Legacy manual deployment script - copy files directly to prod folder
REM No tests, no backup, no health verification!
echo Deploying OrderFlow v1.0 to production...
xcopy /Y app.py C:\OrderFlowProd\
echo Restarting service manually...
start python C:\OrderFlowProd\app.py
echo Done. Please test manually in Postman!
