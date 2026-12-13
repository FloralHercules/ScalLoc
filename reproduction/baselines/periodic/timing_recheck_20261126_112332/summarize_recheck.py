from pathlib import Path
import json,csv,statistics,datetime
r=Path(__file__).parent;cfg=json.loads((r/'job_config.json').read_text());sequences=cfg['sequences'];methods=['DROID-SLAM','ORB-SLAM3','VGGT-SLAM'];details=[];summary=[]
for method in methods:
 for seq in sequences:
  root=r/'results'/method/seq;d=json.loads((root/'completed.json').read_text());events=json.loads((root/'corrections.json').read_text());assert d['frames']>0;assert len(events)==d['attempts']
  details.append({'method':method,'sequence':seq,'frames':d['frames'],'attempts':len(events),'accepted':sum(e['accepted'] for e in events),'map_correction_total_s':sum(e['seconds'] for e in events),'mean_correction_attempt_s':statistics.mean(e['seconds'] for e in events),'map_correction_amortized_s_per_frame':sum(e['seconds'] for e in events)/d['frames'],'replay_and_evaluation_wall_s':d['elapsed_sec'],'native_slam_measured':False})
 selected=[x for x in details if x['method']==method];n=sum(x['frames'] for x in selected);attempts=sum(x['attempts'] for x in selected);seconds=sum(x['map_correction_total_s'] for x in selected)
 summary.append({'method':method+'+periodic-PnP','sequences':len(selected),'frames':n,'attempts':attempts,'accepted':sum(x['accepted'] for x in selected),'extra_s_per_frame':seconds/n,'mean_attempt_s':seconds/attempts,'native_slam_s_per_frame':None,'complete_pipeline_s_per_frame':None})
assert len(details)==9 and len({x['frames'] for x in summary})==1
report={'status':'complete_for_correction_timing','timestamp':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),'scope':'periodic map matching and DSM-assisted PnP pose-reset costs only; cached native SLAM generation and model loading excluded; failed attempts counted','selection':'seed 20261126; one Curve, Orbit, Straight sequence shared by all methods with available native trajectory cache','warmup':'no separate matching warmup; first correction attempt included','local_thesis_files_modified':False,'summary':summary,'details':details}
(r/'timing_summary.json').write_text(json.dumps(report,indent=2))
with (r/'timing_summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
with (r/'timing_per_sequence.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
print(json.dumps(report,indent=2))
