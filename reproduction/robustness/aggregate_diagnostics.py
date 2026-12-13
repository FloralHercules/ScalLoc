"""Postprocess existing E1--E5 logs; no inference or algorithm mutation.

Run aggregate_new_results.py first, with the same results root/output/manifest.
This verifies its input hashes before publishing any diagnostic table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from aggregate_new_results import (Inputs, check, finite, quantile, number,
                                   save_json, retire_stale, condition_label,
                                   EXPECTED_CONDITIONS, EXPECTED_FRAMES)


def integer(value, label):
    value = finite(value, label)
    check(value >= 0 and value.is_integer(), f'Invalid integer {label}: {value}')
    return int(value)


def truth(value):
    return value is True or str(value).lower() in ('true', '1')


class Gates:
    def __init__(self, inputs, root, output, manifest):
        self.inputs, self.root, self.output, self.manifest = inputs, root, output, manifest
        self.verified = set()

    def require(self, core_group, stages):
        status = self.inputs.json(self.output/'new_results_status.json')
        check(Path(status['results_root']).resolve() == self.root, 'Core gate is for a different results root')
        check(status['groups'][core_group]['ready'] is True, f'Core {core_group} integrity gate is not ready')
        proof = self.inputs.json(self.output/'new_results_input_manifest.json')
        paths = {Path(item['path']).resolve(): item for item in proof['files']}
        check(self.manifest in paths, 'Manifest was not included in core validation')
        needed = [path for path in paths if path == self.manifest or any(path.is_relative_to(self.root/stage) for stage in stages)]
        check(bool(needed), 'No corresponding validated inputs')
        for path in needed:
            if path not in self.verified:
                check(self.inputs.digest(path) == paths[path]['sha256'], f'Core-validated input has changed: {path}')
                self.verified.add(path)


def matching_budget(inputs, root, stage):
    folder = root/stage
    protocol = inputs.json(folder/'protocol.json')
    sequences = protocol['sequences']
    terminal = inputs.json(folder/'completed.json')
    rows = []
    for name in sequences:
        seq = folder/name
        marker = inputs.json(seq/'revision_completed.json')
        runtime = finite(marker['runtime_sec'], f'{name} sequence runtime')
        check(runtime > 0, f'Nonpositive runtime: {name}')
        if stage == 'E1_planar_full':
            diag = inputs.csv(seq/'anchor_diagnostics.csv')
            frames = integer(marker['expected_images'], 'expected frames')
            check(len(diag) == frames, f'Incomplete planar match log: {name}')
            calls = sum(integer(row['match_calls'], 'planar matcher calls') for row in diag)
            check(calls == integer(marker['match_calls'], 'marker matcher calls'), f'Planar match count mismatch: {name}')
            direct, guided, bev, templates = calls, 0, 0, 0
            frame_rows = inputs.csv(seq/'trajectory_per_frame_comparison.csv')
            check(len(frame_rows) == frames, 'Planar timing frame coverage mismatch')
            measured_frame_sec = sum(finite(row['frame_compute_sec'], 'frame compute sec') for row in frame_rows)
            check(measured_frame_sec > 0 and measured_frame_sec <= runtime + .1, 'Planar frame timing exceeds sequence timer')
            windows = None
        else:
            frames = integer(marker['frame_count'], 'expected frames')
            timings = inputs.csv(seq/'runtime_window_breakdown.csv')
            audit = inputs.json(seq/'window_anchor_summary.json')
            windows = audit['window_summaries']
            check(len(windows) == len(timings) == integer(marker['window_count'], 'window count'), f'Window timing coverage mismatch: {name}')
            direct = guided = bev = templates = 0
            for timing, window in zip(timings, windows):
                check(integer(timing['window_idx'], 'timing window index') == window['window_idx'], 'Window identity mismatch')
                direct += integer(timing['direct_minima_call_count'], 'direct MINIMA calls')
                guided_value = timing.get('bev_guided_direct_minima_call_count', '')
                if truth(timing.get('bev_guided_ly_retry_executed', False)):
                    check(guided_value not in ('', None), 'Executed rescue has no matching counter')
                guided += integer(guided_value or 0, 'guided retry MINIMA calls')
                if window['bev'].get('enabled', False):
                    anchor = window['anchor']
                    branch = anchor.get('dual_anchor_fusion', {}).get('bev', {}) or anchor
                    coarse = branch.get('bev_coarse_matcher')
                    check(coarse in ('minima', 'template'), 'Executed BEV branch has unknown matcher')
                    # Frozen source invokes exactly one BEV MINIMA call per
                    # enabled non-template branch, including too-few-match exits.
                    if coarse == 'minima': bev += 1
                    else: templates += 1
            calls = direct + guided + bev
            measured_frame_sec = None
        rows.append({'sequence':name, 'frames':frames, 'pipeline_wall_sec':runtime,
                     'minima_calls':calls, 'initial_direct_calls':direct,
                     'guided_retry_calls':guided, 'bev_minima_calls':bev,
                     'bev_template_branch_invocations':templates,
                     'frame_compute_sum_sec':measured_frame_sec,
                     'windows':len(windows) if windows is not None else None})
    count = sum(row['frames'] for row in rows)
    check(len(rows) == 216 and count == EXPECTED_FRAMES, 'Budget data is not 216 trajectories / 28112 frames')
    total_time = sum(row['pipeline_wall_sec'] for row in rows)
    result = {'method':protocol['method'], 'n_trajectories':len(rows), 'n_frames':count,
              'minima_calls':sum(row['minima_calls'] for row in rows),
              'bev_template_branch_invocations':sum(row['bev_template_branch_invocations'] for row in rows),
              'sequence_pipeline_wall_sum_sec':total_time,
              'pipeline_sec_per_frame':total_time/count,
              'compute_frames_per_sec':count/total_time,
              'final_batch_invocation_wall_sec':finite(terminal['elapsed_sec'], 'batch wall time'),
              'sequences':rows}
    result['minima_calls_per_frame'] = result['minima_calls']/count
    return result


def budget_table(title, reference, other):
    lines = [f'# {title}', '', '**状态：对应主比较完整性门槛及匹配／计时日志校验通过。**', '',
             '| 方法 | 轨迹／帧 | MINIMA 调用 | 调用／帧 | BEV template 分支调用 | 序列管线墙钟合计 (s) | 墙钟／帧 (s) | 相对 Full 耗时 |',
             '|---|---|---|---|---|---|---|---|']
    for row in (reference, other):
        lines.append(f'| {row["method"]} | {row["n_trajectories"]}／{row["n_frames"]} | {row["minima_calls"]} | {row["minima_calls_per_frame"]:.3f} | {row["bev_template_branch_invocations"]} | {row["sequence_pipeline_wall_sum_sec"]:.2f} | {row["pipeline_sec_per_frame"]:.4f} | {row["sequence_pipeline_wall_sum_sec"]/reference["sequence_pipeline_wall_sum_sec"]:.3f}× |')
    lines += ['', '表中墙钟时间是各序列已记录管线运行时间之和，不含模型与地图的一次性初始化；不是飞行采集到输出的 live 端到端延迟。它覆盖序列定位和该计时边界内的结果整理，不能当作单个神经网络前向耗时。E1 的序列计时在读取轨迹元数据、建立首帧状态后开始；Full 的序列计时从 run_pipeline 入口开始，因此元数据准备的边界存在小差异。',
              '', 'E1 的 MINIMA 次数来自逐帧调用日志；Full／Full-flat-anchor 来自初次 direct 计数、BEV 引导 direct 重试计数，以及已执行的 BEV-MINIMA 分支（冻结实现每分支一次调用）。BEV template 若出现，单列分支调用，不冒充一次等价 MINIMA 运算。',
              '', 'Planar-H 按帧匹配，Full 按窗口关键帧及救援路径匹配，二者计算预算不同。Full-flat-anchor 虽保留同一调度与规则，几何改变仍可能影响重试次数；配对消融不意味着实际调用数相等。表中据实给出次数和耗时，不预设某方法更省计算。',
              '', f'批次完成标记记录的末次执行墙钟分别为 Full {reference["final_batch_invocation_wall_sec"]:.2f} s、{other["method"]} {other["final_batch_invocation_wall_sec"]:.2f} s。若曾恢复运行，该值只覆盖末次批次执行，不能替代上述逐序列累计量。']
    return '\n'.join(lines)+'\n'


def read_online(inputs, task, expected_frames):
    events = inputs.jsonl(task/'revision_online.jsonl')
    first = sorted((row for row in events if row['first_output']), key=lambda row:row['frame_idx'])
    check([row['frame_idx'] for row in first] == list(range(expected_frames)), 'First-output frame coverage mismatch')
    for row in first:
        for key in ('capture_sec','causal_replay_available_sec','position_error_m','yaw_error_deg'):
            finite(row[key], key)
        check(row['causal_replay_available_sec'] >= row['capture_sec']-1e-8, 'Output precedes frame capture')
    return first, events


def initial_recovery(first, joint=False):
    # Unlike outage recovery, start at the very first output, with no exclusion
    # of any window or waiting for a map-correction restoration boundary.
    for i in range(len(first)-2):
        group = first[i:i+3]
        if group[-1]['frame_idx']-group[0]['frame_idx'] != 2: continue
        correct = all(row['position_error_m'] < 20 and (not joint or row['yaw_error_deg'] < 5) for row in group)
        if correct:
            return {'status':'recovered', 'first_correct_frame':group[0]['frame_idx'],
                    'confirmed_frame':group[-1]['frame_idx'],
                    'confirmed_delay_sec':group[-1]['causal_replay_available_sec']-first[0]['capture_sec']}
    return {'status':'not_recovered' if len(first)>=3 else 'insufficient_observation', 'confirmed_delay_sec':None}


def recovery_summary(rows, key):
    recovered = [row[key] for row in rows if row[key]['status']=='recovered']
    delays = [row['confirmed_delay_sec'] for row in recovered]
    return {'recovered':len(recovered), 'total':len(rows), 'rate_pct':100*len(recovered)/len(rows),
            'not_recovered':sum(row[key]['status']=='not_recovered' for row in rows),
            'insufficient_observation':sum(row[key]['status']=='insufficient_observation' for row in rows),
            'median_confirmed_delay_sec':statistics.median(delays) if delays else None}


def e3_recovery(inputs, root, manifest):
    rows = []
    for cid in ['R0']+[key for key in EXPECTED_CONDITIONS if key.startswith('E3_')]:
        audits = []
        for sequence in manifest['sequences']:
            first, _ = read_online(inputs, root/'robustness_full'/cid/sequence['sequence'], sequence['frame_count'])
            audits.append({'sequence':sequence['sequence'], 'position':initial_recovery(first),
                           'joint_position_yaw':initial_recovery(first,True)})
        rows.append({'condition':cid, 'position':recovery_summary(audits,'position'),
                     'joint_position_yaw':recovery_summary(audits,'joint_position_yaw'), 'sequence_audits':audits})
    sample_size = len(manifest['sequences'])
    lines = ['# E3：初始化误差后的首次输出恢复', '', f'**状态：{18*sample_size} 项鲁棒性完整性门槛及首次输出日志校验通过。**', '',
             '| 条件 | 轨迹 | 位置恢复率 (%) | 位置未恢复／观察不足 | 位置恢复耗时中位数 (s) | 位置＋航向恢复率 (%) | 联合未恢复／观察不足 | 联合耗时中位数 (s) |',
             '|---|---|---|---|---|---|---|---|']
    for row in rows:
        p,j=row['position'],row['joint_position_yaw']
        lines.append(f'| {condition_label(row["condition"])} | {p["total"]} | {p["rate_pct"]:.2f} | {p["not_recovered"]}／{p["insufficient_observation"]} | {number(p["median_confirmed_delay_sec"])} | {j["rate_pct"]:.2f} | {j["not_recovered"]}／{j["insufficient_observation"]} | {number(j["median_confirmed_delay_sec"])} |')
    lines += ['', '位置恢复要求首次连续 3 个首次输出帧的位置误差 <20 m；联合恢复还要求每帧航向误差 <5°。航向初始化实验同时报告联合指标，避免位置暂时正确被误称为完整位姿恢复。',
              '', '与 E5 不同，本表从序列第一帧开始搜索，不等待断锚结束。耗时以第一帧采集时刻为起点，截止第三个合格首次输出结果可用的时刻；R0 对应达到同一阈值的参考时间。仅使用 first_output=True 的在线记录，之后对旧帧的修订和最终轨迹均不参与恢复判定。',
              '', f'恢复率分母为全部 {sample_size} 条；未恢复与观察不足均保留，时间中位数只对已恢复样本计算。时间为结合实测窗口处理耗时的串行重放值，不是实测 live 端到端延迟。']
    return '\n'.join(lines)+'\n', rows


def replay_latency(inputs, root, manifest):
    rows = []
    for cid in EXPECTED_CONDITIONS:
        compute, first_latency, latest_latency, intervals = [], [], [], []
        total_frames = 0; revisions = 0; per_sequence = []
        for sequence in manifest['sequences']:
            task=root/'robustness_full'/cid/sequence['sequence']
            windows=inputs.jsonl(task/'revision_windows.jsonl')
            first,events=read_online(inputs,task,sequence['frame_count'])
            clock=inputs.json(task/'revision_clock.json')
            previous=0.0; seq_compute=0.0; seq_delays=[]
            for i,window in enumerate(windows):
                check(window['window_idx']==i,'Window index mismatch in replay timing')
                duration=finite(window['compute_sec'],'window measured processing')
                check(duration>=0,'Negative window processing duration')
                observed=finite(window['causal_replay_available_sec'],'replay availability')
                capture_end=finite(window['capture_end_sec'],'window last capture')
                rebuilt=max(previous,capture_end)+duration
                check(abs(rebuilt-observed)<1e-6,'Stored serial replay availability is inconsistent with measured processing')
                compute.append(duration);seq_compute+=duration
                latest_latency.append(observed-capture_end)
                if i:intervals.append(observed-previous)
                previous=observed
            for event in first:
                delay=event['causal_replay_available_sec']-event['capture_sec']
                check(abs(event['causal_replay_available_sec']-windows[event['window_idx']]['causal_replay_available_sec'])<1e-6,
                      'First-output timestamp differs from its window publication')
                first_latency.append(delay);seq_delays.append(delay)
            total_frames+=len(first);revisions+=sum(not row['first_output'] for row in events)
            per_sequence.append({'sequence':sequence['sequence'],'clock_source':clock['source'],
                                 'frames':len(first),'windows':len(windows),'measured_window_core_sec':seq_compute,
                                 'first_output_delay_median_sec':statistics.median(seq_delays),
                                 'first_output_delay_P95_sec':quantile(seq_delays,.95)})
        total_compute=sum(compute)
        check(total_compute>0,'No valid processing timing')
        rows.append({'condition':cid,'n_trajectories':len(per_sequence),'n_frames':total_frames,'n_windows':len(compute),
                     'measured_window_core_sum_sec':total_compute,'window_core_mean_sec':statistics.mean(compute),
                     'window_core_P95_sec':quantile(compute,.95),'processing_frames_per_sec':total_frames/total_compute,
                     'first_output_delay_median_sec':statistics.median(first_latency),
                     'first_output_delay_P95_sec':quantile(first_latency,.95),
                     'window_latest_frame_delay_median_sec':statistics.median(latest_latency),
                     'output_update_interval_median_sec':statistics.median(intervals) if intervals else None,
                     'revision_event_count':revisions,'sequences':per_sequence})
    lines=['# S4：实测处理时长驱动的输出延迟重放','',f'**状态：{18*len(manifest["sequences"])} 项完整性门槛及窗口／首次输出计时日志校验通过。**','',
           '| 条件 | 轨迹／帧／窗口 | 窗口核心处理均值 (s) | 处理 P95 (s) | 处理吞吐 (帧/s) | 首发延迟中位数 (s) | 首发延迟 P95 (s) | 窗末帧延迟中位数 (s) | 更新周期中位数 (s) |',
           '|---|---|---|---|---|---|---|---|---|']
    for row in rows:
        cells=[condition_label(row['condition']),f'{row["n_trajectories"]}／{row["n_frames"]}／{row["n_windows"]}']
        cells += [number(row[key]) for key in ('window_core_mean_sec','window_core_P95_sec','processing_frames_per_sec',
                    'first_output_delay_median_sec','first_output_delay_P95_sec','window_latest_frame_delay_median_sec','output_update_interval_median_sec')]
        lines.append('| '+' | '.join(cells)+' |')
    lines += ['', '窗口核心处理时间来自 revision_windows.jsonl 的实测 compute_sec：从窗口入口到在线审计钩子之前，包含重建与定位，但不含钩子之后的日志 I/O、清理、最终汇总和一次性模型初始化。处理吞吐＝全部唯一帧数／实测窗口核心处理时间之和，未把采集等待当作计算时间。',
              '', '每窗模拟可用时间＝max（前窗模拟可用时间，本窗最后一帧采集时间）＋本窗实测核心处理时间。首发延迟按每个唯一帧第一次输出的可用时间减其采集时间计算；窗末帧延迟和相邻窗口更新周期分开列出。所有分位数对相应逐帧／逐窗口原数组计算，不是序列中位数的均值。',
              '', '这是离线串行重放，未实际等待视频实时输入，不能称为 live 端到端延迟，也不能据此证明机载实时部署。若整序列采集时间戳无效，整序列采用声明的标称 1 Hz 时间轴；各序列实际时间轴来源、旧帧修订次数及数值数组汇总见 JSON。']
    return '\n'.join(lines)+'\n',rows


def aggregate(args):
    root,output,manifest_path=Path(args.results_root).resolve(),Path(args.output).resolve(),Path(args.manifest).resolve()
    output.mkdir(parents=True,exist_ok=True)
    inputs=Inputs();gates=Gates(inputs,root,output,manifest_path)
    status={};results={};budget_cache={}
    jobs=[('E1_budget','E1',['E1_planar_full','E2_reference_full'],'E1_budget_results.md'),
          ('E2_budget','E2',['E2_flat_full','E2_reference_full'],'E2_budget_results.md'),
          ('E3_recovery','E3',['robustness_full'],'E3_recovery_results.md'),
          ('S4_replay_latency','E3',['robustness_full'],'S4_replay_latency_results.md')]
    for key,core,stages,filename in jobs:
        status[key]={'ready':False,'requires_core_group':core,'errors':[]}
        try:
            gates.require(core,stages)
            if key in ('E1_budget','E2_budget'):
                for stage in stages:
                    if stage not in budget_cache:budget_cache[stage]=matching_budget(inputs,root,stage)
                reference=budget_cache['E2_reference_full'];other=budget_cache[stages[0]]
                text=budget_table('E1：纯二维基线的计算预算' if key=='E1_budget' else 'E2：几何消融的实际计算预算',reference,other)
                data={'Full':reference,'comparison':other}
            else:
                manifest=inputs.json(manifest_path)
                text,data=(e3_recovery(inputs,root,manifest) if key=='E3_recovery' else replay_latency(inputs,root,manifest))
            (output/filename).write_text(text,encoding='utf-8')
            status[key].update(ready=True,table=filename);results[key]=data
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            status[key]['errors'].append(str(exc));status[key]['retired_previous_table']=retire_stale(output,filename)
    save_json(output/'diagnostics_status.json',{'results_root':str(root),'groups':status})
    save_json(output/'diagnostics_results_bundle.json',results)
    save_json(output/'diagnostics_input_manifest.json',{'files':sorted(inputs.files.values(),key=lambda row:row['path']),
               'script':str(Path(__file__).resolve()),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    lines=['# 实验诊断后处理状态','','| 项目 | 状态 | 正式表 |','|---|---|---|']
    for key,row in status.items():lines.append(f'| {key} | {"校验通过" if row["ready"] else "未完成或日志校验未通过"} | {row.get("table","不发布")} |')
    lines += ['','缺项与具体错误见 diagnostics_status.json。主实验完整性门槛不通过、日志缺失或验证后输入发生改变时，均不会发布正式诊断表。']
    (output/'diagnostics_status.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'published_groups':[key for key,row in status.items() if row['ready']],
                      'status_file':str(output/'diagnostics_status.json')},ensure_ascii=False))
    return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',required=True);parser.add_argument('--output',required=True);parser.add_argument('--manifest',required=True)
    parser.add_argument('--require-all',action='store_true')
    args=parser.parse_args();status=aggregate(args)
    if args.require_all and not all(row['ready'] for row in status.values()):raise SystemExit(2)


if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr,'reconfigure'):sys.stderr.reconfigure(encoding='utf-8')
    main()
