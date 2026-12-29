import ast,json,math,sys,collections
from collections import deque
from statistics import median
from pathlib import Path
import numpy as np
base=Path("tools/mass_com")
sys.path.insert(0,str(base))
from bench import BENCHES,RANGES,plan,choose,read_range
from replay_resident import replay
# Use the actual installed meter function on CPU, without loading the simulation app.
source=(base/"digital_scale.py").read_text()
meter=next(c for c in ast.parse(source).body if getattr(c,'name','')=='ContactWeightSensor')
exec(ast.get_source_segment(source,meter))
for i,b in enumerate(BENCHES):
 assert choose([b.edge*.9,0,0])==b
 signal=np.full((840,3),b.initial_range*9.81*.8)
 assert read_range(signal,9.81,1/120,b.initial_range,ContactWeightSensor)['range_kg']==b.initial_range
 signal[:,1]*=1.5
 assert read_range(signal,9.81,1/120,b.initial_range,ContactWeightSensor)['range_kg']==RANGES[i+1]
try:read_range(np.full((840,3),2e6),9.81,1/120,5,ContactWeightSensor)
except ValueError:pass
else:raise AssertionError("Missed overrange")
print('Range and geometry checks passed')
def verify(p):
 r=json.loads(p.read_text());replay(p)
 print(p.stem,r['status'],r['edge'],r.get("mass_g"),r.get("engine_g"),r.get("error_mm"),r.get("failures"),r.get("reference_issue"))
 with np.load(p.with_suffix(".npz")) as z:
  for t in [dict(label='empty',meter=r["empty_meter"]),r["calibration"],*r['trials']]:
   m=read_range(z[t['label']].astype(float),r['g'],r['dt'],r['initial_range_kg'],ContactWeightSensor)
   for k in m:np.testing.assert_allclose(m[k],t['meter'][k],atol=1e-8)
   print(t["label"],m['range_kg'],round(m['mean_peak_kg'],5),round(m['filtered_peak_kg'],5),t['meter']['stock_overload'])

import csv
dest=Path("runs/bench_1225")
oldroot=(Path(__file__).resolve().parents[2] / "dataset/com_full")
rows=[];poses=[]
for k in 'swivel_chair-njxooh armchair-rtbsof boulder-jzbcis camera_tripod-hnpofr'.split():
 p=Path('runs/bench_four_1225b')/(k+'.json')
 if not p.exists():continue
 verify(p)
 r=json.loads(p.read_text())
 prev=json.loads(next(oldroot.glob('*/'+p.name)).read_text())
 assert prev["status"]=="failed"
 trials=r["trials"]
 highest=max((t["meter"]["range_kg"] for t in trials), default=None)
 meanpeak=max((t["meter"]["mean_peak_kg"] for t in trials),default=None)
 rows.append(dict(asset=k,old=prev["status"],new=r["status"],bbox_m=r["bbox_size"],platform_m=r["edge"],tare_kg=r["board_kg"],standard_kg=r["standard_kg"],measured_standard_kg=r["calibration"]["mass"],calibration_xy_mm=np.linalg.norm(np.array(r["calibration"]["xy"])-r["calibration"]["p"][:2])*1000,initial_range_kg=r["initial_range_kg"],max_selected_range_kg=highest,max_support_average_kg=meanpeak,measured_g=r.get("mass_g"),reference_g=r.get('engine_g'),mass_error_g=abs(r["mass_g"]-r["engine_g"]) if "mass_g" in r else None,com_error_mm=r.get('error_mm'),free=r["free_pose_count"],fixtures=len(trials)-r["free_pose_count"],reference_check=r.get('reference_issue','ok'),failures=r['failures']))
 for t in trials:
  poses.append(dict(asset=k,pose=t["label"],mass_g=t["mass"]*1000,**t["meter"],dynamic_tare=t["dynamic_tare"],shift_mm=np.linalg.norm(t["board_shift"])*1000,loads_kg=np.array(t['F'])/r['g']))
for name,records in [('comparison',rows),('poses',poses)]:
 if records:
  with (dest/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as fh:
   w=csv.DictWriter(fh,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
