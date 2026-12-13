"""Audit retained raw branch candidates; never re-run inference or alter inputs."""
from __future__ import annotations
from portable import CTX
import argparse
import collections
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
HERE = CTX.output
WORK = CTX.root('revision')
SOURCE_SHA = '480bb93acbd133c65a55a216ee3ace0d48ead1f162a3c2003fb9744147990ec9'
LABELS = {'accepted_good': '接受且位置达标', 'accepted_bad': '接受且位置未达标', 'rejected_good': '拒绝但位置达标', 'rejected_bad': '拒绝且位置未达标'}

def check(value, message):
    if not value:
        raise ValueError(message)

def finite(value):
    result = float(value)
    check(math.isfinite(result), 'Nonfinite coordinate or error')
    return result

def point(value):
    check(len(value) == 2, 'Expected 2D point')
    return [finite(x) for x in value]

def matrix(value):
    check(len(value) == 2 and all((len(row) == 3 for row in value)), 'Expected 2 x 3 matrix')
    return [[finite(x) for x in row] for row in value]

def transform(mat, xy):
    return [mat[i][0] * xy[0] + mat[i][1] * xy[1] + mat[i][2] for i in range(2)]

def local_from_prior(prior, world):
    a, b, tx = prior[0]
    c, d, ty = prior[1]
    det = a * d - b * c
    check(math.isfinite(det) and abs(det) > 1e-12, 'Singular prior matrix')
    x, y = (world[0] - tx, world[1] - ty)
    return [(d * x - b * y) / det, (a * y - c * x) / det]

def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def boolean(value):
    if isinstance(value, bool):
        return value
    check(value in ('True', 'False', '1', '0'), f'Invalid boolean: {value!r}')
    return value in ('True', '1')

def atomic_text(path, text):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text, encoding='utf-8', newline='\n')
    temporary.replace(path)

def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'

def csv_text(rows):
    check(bool(rows), 'No rows to publish')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()

class Inputs:

    def __init__(self):
        self.files = {}

    def raw(self, path):
        path = path.resolve()
        value = path.read_bytes()
        self.files[str(path)] = {'path': str(path), 'bytes': len(value), 'sha256': hashlib.sha256(value).hexdigest()}
        return value

    def json(self, path):
        return json.loads(self.raw(path).decode('utf-8-sig'))

    def csv(self, path):
        return list(csv.DictReader(io.StringIO(self.raw(path).decode('utf-8-sig'))))

def audit(args):
    root, output = (Path(args.source_root).resolve(), Path(args.output).resolve())
    output.mkdir(parents=True, exist_ok=True)
    validation_path = output / 'validation.json'
    validation = {'ready': False, 'scope': 'retained_raw_branch_candidates_not_final_window_confusion_matrix', 'source_root': str(root), 'threshold_m': args.threshold_m, 'comparison': 'error < threshold; equality is not good', 'errors': []}
    atomic_text(validation_path, json_text(validation))
    inputs = Inputs()
    try:
        code = Path(__file__).resolve()
        source = WORK / 'ScalLoc1_remote.py'
        check(hashlib.sha256(inputs.raw(source)).hexdigest() == SOURCE_SHA, 'Frozen source SHA mismatch')
        inputs.raw(code)
        folders = sorted((path.parent for path in root.glob('*/anchor_diagnostics.csv')))
        check(len(folders) == 216, 'Expected all 216 original trajectories')
        expected_folders = {path.parent.name for path in root.glob('*/window_anchor_summary.json')}
        check(expected_folders == {path.name for path in folders}, 'Summary/CSV sequence set mismatch')
        candidates, windows, differences = ([], [], [])
        counts = {branch: collections.Counter() for branch in ('Direct', 'BEV')}
        skipped = {branch: collections.Counter() for branch in counts}
        extras = {branch: collections.Counter() for branch in counts}
        maximum = collections.defaultdict(float)
        total_frames, window_count, accepted_windows = (0, 0, 0)
        for folder in folders:
            diagnostic = inputs.csv(folder / 'anchor_diagnostics.csv')
            summaries = inputs.json(folder / 'window_anchor_summary.json')['window_summaries']
            frame_rows = inputs.csv(folder / 'trajectory_per_frame_comparison.csv')
            frame_map = {row['frame']: row for row in frame_rows}
            check(len(frame_map) == len(frame_rows), 'Duplicate frame identifiers')
            total_frames += len(frame_rows)
            check(len(diagnostic) == len(summaries), f'Window coverage mismatch: {folder.name}')
            for index, (diag, win) in enumerate(zip(diagnostic, summaries)):
                check(int(diag['window_idx']) == win['window_idx'] == index, 'Window order mismatch')
                check(int(diag['start_idx']) == win['start_idx'] and int(diag['end_idx']) == win['end_idx'], 'Window range mismatch')
                names = win['frame_names']
                center = len(names) // 2
                check(int(diag['center_local_idx']) == center and diag['center_frame'] == names[center], 'Center-frame mismatch')
                check(names == [row['frame'] for row in frame_rows[win['start_idx']:win['end_idx']]], 'Window/frame identity mismatch')
                anchor = win['anchor']
                check(anchor['gt_center_source'] == diag['gt_center_source'] == 'filename', 'GT not associated by filename')
                check(anchor['gt_center_frame'] == diag['gt_center_frame'] == names[center], 'GT center identity mismatch')
                final_accepted = boolean(win['anchor_accepted'])
                check(final_accepted == boolean(diag['anchor_accepted']), 'Final acceptance mismatch')
                prior = matrix(win['local_to_utm_before_local_anchor'])
                prior_world = point(win['camera_utm_before_local_anchor'][center])
                local = local_from_prior(prior, prior_world)
                closure = distance(transform(prior, local), prior_world)
                gt = point(anchor['gt_center_utm'])
                reference = frame_map[names[center]]
                check(distance(gt, [finite(reference['gt_easting']), finite(reference['gt_northing'])]) <= 1e-06, 'GT coordinates differ from per-frame reference')
                check(distance(gt, [finite(diag['gt_center_e']), finite(diag['gt_center_n'])]) <= 1e-06, 'GT CSV/JSON mismatch')
                check(distance(prior_world, point(anchor['prior_center_utm'])) <= 1e-06, 'Prior center mismatch')
                prior_error = distance(prior_world, gt)
                check(abs(prior_error - finite(diag['prior_center_to_gt_m'])) <= 1e-06, 'Prior error mismatch')
                maximum['prior_inverse_roundtrip_m'] = max(maximum['prior_inverse_roundtrip_m'], closure)
                check(closure <= 1e-06, 'Prior coordinate inversion failed roundtrip')
                window_count += 1
                accepted_windows += final_accepted
                fusion = anchor['dual_anchor_fusion']
                retained = {}
                for branch, object_key, raw_key, raw_input, csv_flag in (('Direct', 'multiframe', 'raw_candidate_matrix', local, 'multiframe_branch_accepted'), ('BEV', 'bev', 'raw_residual_sim2', prior_world, 'bev_branch_accepted')):
                    item = fusion[object_key]
                    branch_accepted = boolean(item.get('accepted', False))
                    check(branch_accepted == boolean(diag[csv_flag]), f'Branch status CSV/JSON mismatch: {branch}')
                    raw = item.get(raw_key)
                    if raw is None:
                        check(not branch_accepted, 'Accepted branch has no raw candidate')
                        skipped[branch][item.get('reason', '')] += 1
                        continue
                    mat = matrix(raw)
                    proposed = transform(mat, raw_input)
                    error = distance(proposed, gt)
                    good = error < args.threshold_m
                    category = ('accepted_' if branch_accepted else 'rejected_') + ('good' if good else 'bad')
                    counts[branch][category] += 1
                    guided = bool(item.get('bev_guided_ly_retry_used', False)) if branch == 'Direct' else False
                    scale_only = bool(item.get('scale_observation_only', False))
                    extras[branch]['guided_replacements'] += guided
                    extras[branch]['scale_observation_only'] += scale_only
                    extras[branch]['branch_rejected_final_window_accepted'] += not branch_accepted and final_accepted
                    extras[branch]['branch_accepted_final_window_rejected'] += branch_accepted and (not final_accepted)
                    row = {'sequence': folder.name, 'window_idx': index, 'center_frame': names[center], 'pipeline_branch': win['pipeline_branch'], 'branch': branch, 'raw_matrix_path': f'anchor.dual_anchor_fusion.{object_key}.{raw_key}', 'raw_input_coordinates': 'window_local_xy' if branch == 'Direct' else 'prior_utm_xy', 'raw_matrix_json': json.dumps(mat, separators=(',', ':')), 'local_center_x': local[0], 'local_center_y': local[1], 'prior_center_e': prior_world[0], 'prior_center_n': prior_world[1], 'candidate_e': proposed[0], 'candidate_n': proposed[1], 'gt_e': gt[0], 'gt_n': gt[1], 'candidate_error_m': error, 'threshold_m': args.threshold_m, 'position_good': good, 'branch_accepted': branch_accepted, 'category': category, 'branch_reason': item.get('reason', ''), 'scale_observation_only': scale_only, 'guided_replacement': guided, 'final_window_accepted': final_accepted, 'prior_inverse_roundtrip_m': closure, 'source_summary': str(folder / 'window_anchor_summary.json')}
                    candidates.append(row)
                    retained[branch] = row
                post_error = anchor.get('candidate_center_to_gt_m')
                if final_accepted:
                    check(post_error is not None, 'Accepted window has no post-fusion candidate')
                    post = point(anchor['candidate_center_utm'])
                    check(abs(distance(post, gt) - finite(post_error)) <= 1e-06, 'Post-fusion coordinate/error inconsistency')
                    check(abs(finite(post_error) - finite(diag['candidate_center_to_gt_m'])) <= 1e-06, 'Post-fusion error CSV/JSON mismatch')
                    primary = 'BEV' if win['pipeline_branch'] == 'orbit_legacy_bev' else 'Direct'
                    raw_row = retained[primary]
                    delta = abs(raw_row['candidate_error_m'] - finite(post_error))
                    center_delta = distance([raw_row['candidate_e'], raw_row['candidate_n']], post)
                    maximum['accepted_raw_vs_post_error_difference_m'] = max(maximum['accepted_raw_vs_post_error_difference_m'], delta)
                    maximum['accepted_raw_vs_post_center_distance_m'] = max(maximum['accepted_raw_vs_post_center_distance_m'], center_delta)
                    differences.append({'sequence': folder.name, 'window_idx': index, 'primary_branch': primary, 'raw_error_m': raw_row['candidate_error_m'], 'post_fusion_error_m': finite(post_error), 'absolute_error_difference_m': delta, 'center_distance_m': center_delta, 'different_gt1e6': delta > 1e-06, 'position_label_differs': raw_row['position_good'] != (finite(post_error) < args.threshold_m)})
                else:
                    check(post_error is None and diag['candidate_center_to_gt_m'] == '', 'Unexpected post-fusion candidate on rejected window')
                windows.append({'sequence': folder.name, 'window_idx': index, 'final_window_accepted': final_accepted, 'direct_candidate': 'Direct' in retained, 'bev_candidate': 'BEV' in retained, 'direct_branch_accepted': retained.get('Direct', {}).get('branch_accepted', ''), 'bev_branch_accepted': retained.get('BEV', {}).get('branch_accepted', '')})
        check(total_frames == 28112 and window_count == 2618, 'Not the original full 216 / 28112 / 2618 benchmark')
        check(skipped['Direct'] == {'skipped_by_orbit_legacy_bev_state': 945}, 'Unexpected missing Direct raw candidates')
        check(skipped['BEV'] == {'not_triggered': 1609}, 'Unexpected missing BEV raw candidates')
        check(sum(counts['Direct'].values()) == 1673 and sum(counts['BEV'].values()) == 1009, 'Unexpected branch candidate coverage')
        pie, summaries = ([], [])
        for branch in ('Direct', 'BEV'):
            n = sum(counts[branch].values())
            accepted = counts[branch]['accepted_good'] + counts[branch]['accepted_bad']
            rejected = n - accepted
            summaries.append({'branch': branch, 'n_candidates': n, 'accepted': accepted, 'rejected': rejected, **{key: counts[branch][key] for key in LABELS}, **extras[branch]})
            for key, label in LABELS.items():
                decision = 'accepted' if key.startswith('accepted_') else 'rejected'
                denominator = accepted if decision == 'accepted' else rejected
                count = counts[branch][key]
                pie.append({'branch': branch, 'category': key, 'label': label, 'decision': decision, 'count': count, 'branch_denominator': n, 'decision_denominator': denominator, 'pct_of_branch': 100 * count / n, 'pct_of_decision': 100 * count / denominator, 'threshold_m': args.threshold_m, 'comparison': 'error < threshold'})
            check(abs(sum((row['pct_of_branch'] for row in pie if row['branch'] == branch)) - 100) < 1e-09, 'Branch percentage sum')
            for decision in ('accepted', 'rejected'):
                check(abs(sum((row['pct_of_decision'] for row in pie if row['branch'] == branch and row['decision'] == decision)) - 100) < 1e-09, 'Decision percentage sum')
        changed = sum((row['different_gt1e6'] for row in differences))
        changed_label = sum((row['position_label_differs'] for row in differences))
        proof = {'source_root': str(root), 'files': list(inputs.files.values()), 'frozen_source_sha256': SOURCE_SHA, 'script_sha256': hashlib.sha256(code.read_bytes()).hexdigest()}
        lines = ['# Direct／BEV 保留原始候选的分支诊断', '', '**统计单位：分支最后保留的 raw 几何候选及该分支的 accepted 状态。不是最终 2,618 窗口的混淆矩阵，也不是所有匹配／重试尝试。**', '', f'位置达标定义为候选窗口中心水平误差严格小于 {args.threshold_m:g} m，等于或大于阈值为未达标，与上级候选诊断表保持一致；不判断航向、尺度、匹配真实性、持续恢复或验证规则的全面正确性。', '', '| 分支 | 候选数 | 接受且达标 | 接受且未达标 | 拒绝但达标 | 拒绝且未达标 |', '|---|---:|---:|---:|---:|---:|']
        for row in summaries:
            cells = [row['branch'], str(row['n_candidates'])]
            cells += [f"{row[key]} ({100 * row[key] / row['n_candidates']:.2f}%)" for key in LABELS]
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines += ['', '表中百分比的分母是该分支全部保留候选。pie_data.csv 同时提供 pct_of_branch 和 pct_of_decision：前者用于每分支四扇区图，后者用于在每分支内分别绘制接受组、拒绝组的两扇区图。不要混用分母。', '', '## 计算与候选阶段', '', 'P 为 local_to_utm_before_local_anchor，p 为 camera_utm_before_local_anchor 的窗口中心。先解 q = inverse(P[:,:2]) × (p − P[:,2])，并核查 P(q) 与 p 闭环。Direct 用 raw_candidate_matrix(q)；BEV 用 raw_residual_sim2(p)。二者分别取 anchor.dual_anchor_fusion.multiframe 和 .bev 中的 accepted，不使用最终窗口 anchor_accepted。GT 使用相同中心帧的 gt_center_utm，并与逐帧 CSV 复核。', '', 'Direct 的 945 个缺候选窗口均为 orbit 策略跳过，BEV 的 1,609 个均为未触发；它们不是数值缺失或拒绝，分别排除于分支分母。两分支可出现在同一窗口，两个分母不能相加后解释为独立窗口数。Direct 有 13 个 guided retry 替换后的最后保留候选，早期被覆盖的尝试未重新计入。', '', 'BEV 有 41 个仅尺度观测，属于分支未接受位姿候选的子集，不能解释为完全丢弃地图信息。分支拒绝而窗口最终接受：Direct 2 个、BEV 8 个；BEV 分支接受而窗口最终拒绝 1 个，体现救援／融合层与分支层决策的不同。', '', '这里的 accepted 是归档分支状态，可能包含匹配几何检查之外的策略判定；例如 BEV 分支可因 guided retry 失败策略而被抑制。不能将本表称作只评估单一几何阈值的验证器混淆矩阵。Direct 的 yaw 尝试也只保留最后选择的 raw 矩阵。', '', 'CSV candidate_center_to_gt_m 是经过分支验证、救援融合及组件处理后的 pose 提议，仍在后续应用、软混合、首帧锁定及最终拼接之前。它不是这里的 raw 候选。248 个窗口级拒绝没有这一阶段的 pose 候选，但都有可重建分支假设：207 个有一个 BEV 假设，41 个各有 Direct 与 BEV 两个假设。没有按 GT 选择其中更好的假设。', '', f"接受窗口的主分支 raw 与 post-fusion candidate 误差有 {changed} 个差异超过 1e-6 m，最大差 {maximum['accepted_raw_vs_post_error_difference_m']:.8f} m；在当前阈值下有 {changed_label} 个达标标签改变。坐标反算闭环最大误差 {maximum['prior_inverse_roundtrip_m']:.3g} m。详细证据见 accepted_raw_vs_post.csv。", '', '## 文件与复现', '', 'candidate_data.csv 保存逐候选输入矩阵、坐标、误差、分支决定和窗口决定；window_coverage.csv 保留全部窗口及分支覆盖；counts.csv 和 pie_data.csv 为表格、饼图数据；input_manifest.json 保存全部原始 JSON／CSV 与代码的 SHA256；validation.json 的 ready 必须为 true 才发布。', '', '运行：python reproduction/statistics/run_raw.py branch_diagnostics --config local-statistics.json --output outputs/raw_branches。仅用 Python 标准库，不调用模型或 GPU。']
        payloads = {'candidate_data.csv': csv_text(candidates), 'window_coverage.csv': csv_text(windows), 'accepted_raw_vs_post.csv': csv_text(differences), 'counts.csv': csv_text(summaries), 'pie_data.csv': csv_text(pie), 'input_manifest.json': json_text(proof), 'audit.md': '\n'.join(lines) + '\n'}
        for name, value in payloads.items():
            atomic_text(output / name, value)
        validation.update(ready=True, sequences=216, frames=total_frames, windows=window_count, final_accepted_windows=accepted_windows, retained_candidates=len(candidates), branch_counts=summaries, skipped={k: dict(v) for k, v in skipped.items()}, geometry_validation_maxima=dict(maximum), accepted_raw_post_different=changed, accepted_raw_post_label_different=changed_label, candidates_exactly_at_threshold=sum((row['candidate_error_m'] == args.threshold_m for row in candidates)), input_files=len(inputs.files), source_sha256=SOURCE_SHA, script_sha256=proof['script_sha256'], artifacts={name: {'path': str(output / name), 'sha256': hashlib.sha256((output / name).read_bytes()).hexdigest()} for name in payloads})
    except (OSError, ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as exc:
        validation['errors'].append(str(exc))
    atomic_text(validation_path, json_text(validation))
    print(json.dumps({'ready': validation['ready'], 'validation': str(validation_path), 'errors': validation['errors']}, ensure_ascii=False))
    return validation

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', default=CTX.path('@scalloc/Result/ws12_kf3_20260824_113209'))
    parser.add_argument('--output', default=str(HERE))
    parser.add_argument('--threshold-m', type=float, default=20)
    args = parser.parse_args()
    if not math.isfinite(args.threshold_m) or args.threshold_m <= 0:
        parser.error('--threshold-m must be positive and finite')
    if not audit(args)['ready']:
        raise SystemExit(2)
if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    main()
