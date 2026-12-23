"""Offline-only reproduction, writes solely to this analysis directory / tmp."""
from pathlib import Path
import os,subprocess,sys
here=Path(__file__).resolve().parent
env=dict(os.environ,MPLCONFIGDIR='/tmp/gravity-mpl',PYTHONDONTWRITEBYTECODE='1')
for name in ['analyze.py','compare_policies.py','write_policy_report.py','write_report.py']:
    subprocess.run([sys.executable,'-B',str(here/name)],cwd=here.parents[1],env=env,check=True)
