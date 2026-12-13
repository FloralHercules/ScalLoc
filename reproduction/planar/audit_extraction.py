"""Read-only audit of SRT sampling vs existing benchmark telemetry CSVs."""
import argparse
import bisect
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--video-root',required=True,help='External acquisition archive containing pipeline.py and original SRTs')
    ap.add_argument('--dataset',default=str(Path(__file__).resolve().parents[2]/'data/Thermal-Oblique/test/changsha'))
    ap.add_argument('--output',default=str(Path(__file__).resolve().parents[2]/'outputs/reproduction/extraction_audit'))
    args=ap.parse_args();root=Path(args.video_root);dataset=Path(args.dataset);out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('readonly_extraction_pipeline',root/'pipeline.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    summaries=[];detail=[];missing=[]
    for csv_path in sorted(dataset.glob('*/Thermal_info.csv')):
        name=csv_path.parent.name;srt=root/'低分辨率DSM-dataset'/f'{name}_T.srt'
        if not srt.exists():missing.append(name);continue
        records=module.parse_srt_frames(srt)
        frames=sorted(records.values(),key=lambda r:r['TimeMsec'])
        times=[r['TimeMsec'] for r in frames]
        selected=[]
        for idx,target in enumerate(range(int(times[0]),int(times[-1])+1,1000)):
            j=bisect.bisect_left(times,target)
            ids=sorted(set([max(0,j-1),min(len(times)-1,j)]))
            best=min(ids,key=lambda i:abs(times[i]-target))
            if abs(times[best]-target)<500:selected.append((idx,target,frames[best]))
        with csv_path.open(encoding='utf-8-sig',newline='') as f: csv_rows=list(csv.DictReader(f))
        by_idx={int(Path(r['filename']).stem.rsplit('_f',1)[1]):r for r in csv_rows}
        mismatch=0;missing_selected=0;errors=[];field_count={}
        for idx,target,row in selected:
            errors.append(row['TimeMsec']-target)
            record=by_idx.get(idx)
            if record is None:missing_selected+=1;continue
            pairs={'lat':'GpsLatitude','lon':'GpsLongitude','abs_height':'AbsoluteAltitude',
                   'rel_height':'RelativeAltitude','pitch':'GimbalPitchDegree','roll':'GimbalRollDegree',
                   'yaw':'FlightYawDegree'}
            bad=[]
            for field,key in pairs.items():
                if abs(float(record[field])-float(row[key]))>1e-9:
                    bad.append(field);field_count[field]=field_count.get(field,0)+1
            if record['date'].replace('T',' ')!=row['DateTimeOriginal']:
                bad.append('date');field_count['date']=field_count.get('date',0)+1
            mismatch+=bool(bad)
            detail.append(dict(sequence=name,sample_index=idx,video_frame_index=row['FrameCnt'],
                target_ms=target,srt_time_ms=row['TimeMsec'],target_delta_ms=row['TimeMsec']-target,
                fields_match=not bad,mismatch_fields=','.join(bad)))
        summaries.append(dict(sequence=name,srt_frames=len(frames),srt_first_frame_cnt=frames[0]['FrameCnt'],
            selected_count=len(selected),csv_count=len(csv_rows),missing_csv_indices=missing_selected,
            mismatched_rows=mismatch,fields_mismatched=field_count,
            mean_abs_target_delta_ms=float(np.mean(np.abs(errors))),
            max_abs_target_delta_ms=float(np.max(np.abs(errors)))))
    for filename,rows in [('per_sequence.csv',summaries),('per_sample.csv',detail)]:
        if rows:
            with (out/filename).open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    errors=np.asarray([r['target_delta_ms'] for r in detail])
    summary=dict(dataset=str(dataset),srt_source=str(root/'低分辨率DSM-dataset'),
        sequences=len(summaries),sampled_rows=len(detail),missing_srt=missing,
        csv_rows=sum(r['csv_count'] for r in summaries),
        mismatched_rows=sum(r['mismatched_rows'] for r in summaries),
        missing_csv_indices=sum(r['missing_csv_indices'] for r in summaries),
        nonzero_first_FrameCnt=sum(r['srt_first_frame_cnt']!=0 for r in summaries),
        mean_abs_target_delta_ms=float(np.mean(np.abs(errors))),
        max_abs_target_delta_ms=float(np.max(np.abs(errors))),
        p95_abs_target_delta_ms=float(np.percentile(np.abs(errors),95)),
        interpretation='Delta is SRT-sample timestamp versus nominal 1Hz grid; not sensor sync error, GNSS error or image exposure timing calibration.',
        yaw_definition='CSV yaw is SRT gb_yaw (gimbal/camera heading), not independent aircraft body yaw.')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
