"""Chạy toàn bộ từ 01 đến 10; dùng để chuẩn bị trước giờ học."""
import subprocess, sys
from common import ROOT
for script in sorted(ROOT.glob('[0-9][0-9]_*.py')):
    if script.name.startswith('00_'): continue
    print('\n===',script.name,'===',flush=True)
    subprocess.run([sys.executable,str(script)],cwd=ROOT,check=True)
