"""Regression cases for the GB10 clock incident and idle/partial-load cases."""
import runpy
from pathlib import Path
check=runpy.run_path(str(Path(__file__).with_name('spark-gpu-check')))['classify']
def status(clocks, util=96, test=False):
    return check([dict(mhz=c,util=util) for c in clocks], test)[1]
assert status([617,624,624,617],test=True)==1
assert status([2561,2554,2554,2554],test=True)==0
assert status([620]*5,util=2)==2
assert status([2489]*5,util=2)==2
assert status([617,624,630,624,611])==1
assert status([620,2450,2496,2520,2490])==0
assert status([1280]*5)==1
print('PASS recovered, low, idle, brief clock dip, intermediate clock')
