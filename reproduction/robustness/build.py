"""Auditable, fail-closed patch of the frozen ScalLoc source. No model imports."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = "480bb93acbd133c65a55a216ee3ace0d48ead1f162a3c2003fb9744147990ec9"


def build(source, destination):
    source, destination = Path(source), Path(destination)
    raw = source.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != SOURCE_SHA256:
        raise ValueError(f"Frozen source mismatch: {actual}")
    text = raw.decode("utf-8").replace("\r\n", "\n")
    changes = []

    def replace(old, new, count=1):
        nonlocal text
        found = text.count(old)
        if found != count:
            raise ValueError(f"Patch anchor expected {count}, found {found}: {old[:90]}")
        text = text.replace(old, new)
        changes.append({"anchor": old[:160], "occurrences": count})

    replace('ROOT = Path(__file__).resolve().parent',
            'ROOT = Path(os.environ.get("SCALLOC_PROJECT_ROOT", str(Path(__file__).resolve().parent))).resolve()\n'
            'from revision_hooks import apply_initial_prior, apply_frame_bias, record_start, record_window\n'
            'REVISION_CONFIG = {}')
    replace('    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")\n    if batch_save_root is None:',
            '    # Keep evaluation GT untouched; algorithmic first-frame values are a separate copy.\n'
            '    initial_gt = dict(first_gt)\n'
            '    initial_prior = dict(first_gt)\n'
            '    revision_config = dict(REVISION_CONFIG)\n'
            '    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")\n    if batch_save_root is None:')
    anchor = '    first_e, first_n = legacy.deg2utm(REGION_NAME, region_config, first_gt["lon"], first_gt["lat"])'
    replace(anchor, anchor + '\n'
            '    first_e, first_n, initial_prior = apply_initial_prior(first_e, first_n, initial_prior, revision_config)\n'
            '    record_start(save_dir, dataset_name, revision_config, initial_gt, initial_prior, first_e, first_n)')
    # All algorithmic consumers AFTER injection use the prior, including locks,
    # optional pose graph anchors and final first-frame serialization.
    injection_end = text.index('    record_start(save_dir, dataset_name, revision_config, initial_gt, initial_prior, first_e, first_n)')
    before, after = text[:injection_end], text[injection_end:]
    import re
    after = re.sub(r'\bfirst_gt\b', 'initial_prior', after)
    text = before + after
    replace('            frame_metadata.append({',
            '            pitch_value, rel_height_value, abs_height_value = apply_frame_bias(\n'
            '                pitch_value, rel_height_value, abs_height_value, revision_config)\n'
            '            frame_metadata.append({')
    replace('                    float(gt_center_row["pitch"])',
            '                    float(frame_metadata[center_local_idx_for_gate]["pitch_deg"])')
    replace('                    float(gt_center_row["rel_height"])',
            '                    float(frame_metadata[center_local_idx_for_gate]["rel_height_m"])')
    replace('        window_started = time.perf_counter()',
            '        window_started = time.perf_counter()\n'
            '        outage_active = (int(revision_config.get("outage_start_window", 2)) <= window_idx\n'
            '            < int(revision_config.get("outage_start_window", 2)) + int(revision_config.get("outage_windows", 0)))\n'
            '        revision_scale_before = float(sequence_metric_scale_multiplier)')
    begin = '        stage_started = time.perf_counter()\n        if sequence_uses_legacy_bev_orbit:\n            # This is intentionally the old BEV-only anchor route:'
    finish = '        scale_observation_only = bool(anchor_stats.get("scale_observation_only", False))'
    start, stop = text.index(begin), text.index(finish)
    original = text[start:stop]
    guarded = '        if not outage_active:\n' + ''.join('    ' + ln if ln.strip() else ln for ln in original.splitlines(keepends=True))
    guarded += '''        else:
            # No map matching, BEV rasterization, rescue, or candidate fusion executes.
            residual = None
            multiframe_anchor_stats = {"accepted": False, "reason": "controlled_anchor_outage"}
            bev_meta = {"enabled": False, "reason": "controlled_anchor_outage"}
            bev_guided_ly_stats = {"executed": False, "accepted": False, "reason": "controlled_anchor_outage"}
            bev_rescue_triggered = False
            bev_rescue_lost_mode = False
            bev_extra_margin_m = 0.0
            pending_bev_rescue = None
            temporal_confirmation = {"status": "cleared_by_controlled_outage", "pending_after": False}
            anchor_stats = {"accepted": False, "reason": "controlled_anchor_outage",
                            "scale_observation_only": False, "controlled_outage": True}
            stage_started = time.perf_counter()
'''
    text = text[:start] + guarded + text[stop:]
    changes.append({"operation": "guard_complete_anchor_candidate_block", "original_lines": len(original.splitlines())})
    replace('        scale_filter_has_observation = bool(\n            sequence_sequential_scale_filter_enabled',
            '        scale_filter_has_observation = bool(\n            not outage_active and sequence_sequential_scale_filter_enabled')
    replace('        window_summaries.append(summary)',
            '        if outage_active:\n'
            '            assert residual is None and not anchor_accepted and not scale_observation_only\n'
            '            assert not scale_filter_has_observation\n'
            '            assert float(sequence_metric_scale_multiplier) == revision_scale_before\n'
            '            assert np.allclose(camera_utm, camera_utm_before_anchor, rtol=0, atol=1e-7)\n'
            '        record_window(save_dir, summary, indices, names, camera_utm, camera_yaw,\n'
            '            frame_metadata, gt_by_stem, gt_df, legacy, REGION_NAME, region_config,\n'
            '            initial_prior, first_e, first_n, outage_active, revision_scale_before,\n'
            '            sequence_metric_scale_multiplier, time.perf_counter() - window_started,\n'
            '            time.perf_counter() - run_start)\n'
            '        window_summaries.append(summary)')
    ast.parse(text)
    compile(text, str(destination), 'exec')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding='utf-8', newline='\n')
    report = {"source": str(source), "source_sha256": actual,
              "patched_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
              "patches": changes, "evaluation_gt_mutated": False}
    destination.with_suffix('.patch.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source'); p.add_argument('destination')
    a = p.parse_args()
    print(json.dumps(build(a.source, a.destination), indent=2))
