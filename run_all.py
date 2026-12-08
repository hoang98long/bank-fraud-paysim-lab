"""Run trong IDE để chuẩn bị toàn bộ bài thực hành."""
import subprocess
import sys
from config import ROOT, USE_DEMO, RAW, RUN_FINAL_TEST

if USE_DEMO and not RAW.exists():
    subprocess.run([sys.executable, str(ROOT / '00_make_demo.py')], cwd=ROOT, check=True)
for script in sorted(ROOT.glob('[0-9][0-9]_*.py')):
    if script.name.startswith('00_') or (script.name.startswith('11_') and not RUN_FINAL_TEST):
        continue
    print('\n===', script.name, '===', flush=True)
    subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)
