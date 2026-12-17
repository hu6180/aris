@echo off
cd /d "D:\Documents\quark-agent\u19y4uoiu\default\aris-research\code"
echo === Step 1: verify_numpy.py ===
python verify_numpy.py
echo.
echo === Step 2: gnn_dqn import check ===
python -c "import sys; sys.path.insert(0,'.'); from gnn_dqn import GA_FDQN; print('gnn_dqn import OK')"
echo.
echo === Step 3: run.py E1 50-step test ===
python run.py --exp E1 --seed 0 --epochs 50
echo.
echo === ALL DONE ===
