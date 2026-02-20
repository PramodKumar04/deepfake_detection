@echo off
cd frontend
echo Installing chart.js and react-chartjs-2...
call npm install chart.js react-chartjs-2 --save --verbose > install.log 2>&1
echo Installation complete.
type install.log
