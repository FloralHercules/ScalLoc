"""CPU-only checks for public baseline resource plumbing and replay cache inputs."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import baseline_runtime as runtime
import prepare_cache


class BaselineTests(unittest.TestCase):
    def tearDown(self):
        runtime._CONFIG = None

    def test_preflight_does_not_import_models_or_numerical_libraries(self):
        code = (f"import sys;sys.path.insert(0,{str(BASE)!r});import run;"
                "r=run.preflight('DROID-SLAM-C');assert r['ready'] is False;"
                "assert 'torch' not in sys.modules;assert 'numpy' not in sys.modules")
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_mapping_has_exactly_twelve_paper_rows(self):
        rows = json.loads((BASE / "methods.json").read_text())
        expected = {"ScalLoc", "Direct-only", "BEV-only", "SCC-Loc", "OrthoLoC", "OrthoTrack",
                    "DROID-SLAM", "ORB-SLAM3", "VGGT-SLAM", "DROID-SLAM-C", "VGGT-SLAM-C", "ORB-SLAM3-C"}
        self.assertEqual({name for name, row in rows.items() if row["paper_main_table"]}, expected)

    def test_paths_resolve_beside_config_not_cwd(self):
        runtime._CONFIG = {"_base": str(BASE), "resources": {"minima_weights": "weights/model.pth"}, "sources": {}}
        self.assertEqual(runtime.resource("minima_weights"), BASE / "weights" / "model.pth")

    def test_resource_adaptation_changes_only_load_location(self):
        original = "import os\nweights_root = './Matching_Models/MINIMA/weights'\nx = 3000\n"
        adapted = runtime.adapt_external_source("MINIMA", "MINIMA_match1.py", original)
        self.assertIn("resource('minima_weights').parent", adapted)
        self.assertIn("x = 3000", adapted)
        compile(adapted, "resource_adapter", "exec")

    def test_cache_requires_full_frames_and_ground_plane(self):
        import numpy as np
        with tempfile.TemporaryDirectory(dir=BASE) as name:
            directory = Path(name).resolve()
            self.assertIn(BASE.resolve(), directory.parents)
            sequence = SimpleNamespace(name="sequence", frames=[SimpleNamespace(name="f0"), SimpleNamespace(name="f1")])
            raw = np.array([[0., 0., 0., 0., 0., 0., 1.], [1., 0., 0., 0., 0., 0., 1.]])
            np.save(directory / "droid_traj_est.npy", raw)
            summary = {"sequence": "sequence", "frame_count": 2, "metadata": {"height_scale": {
                "scale_m_per_droid_unit": 100., "ground_plane": {"z_ax_by_c": [0., 0., -1.]}}}}
            metric_file = directory / "sequence_metrics.json"
            metric_file.write_text(json.dumps(summary))
            info, path = prepare_cache.prepare_info("DROID-SLAM", directory, sequence)
            self.assertEqual(info["raw_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(info["images"], ["f0", "f1"])
            summary["frame_count"] = 1
            metric_file.write_text(json.dumps(summary))
            with self.assertRaises(ValueError):
                prepare_cache.prepare_info("DROID-SLAM", directory, sequence)
            summary["frame_count"] = 2
            del summary["metadata"]["height_scale"]["ground_plane"]
            metric_file.write_text(json.dumps(summary))
            with self.assertRaises(KeyError):
                prepare_cache.prepare_info("DROID-SLAM", directory, sequence)

    def test_vggt_overlap_rows_preserve_historical_last_row_replay(self):
        import numpy as np
        with tempfile.TemporaryDirectory(dir=BASE) as name:
            directory = Path(name).resolve()
            self.assertIn(BASE.resolve(), directory.parents)
            sequence = SimpleNamespace(name="sequence", frames=[
                SimpleNamespace(name="f0", rel_height_m=100.), SimpleNamespace(name="f1")])
            raw = np.array([[0., 0., 0., 0., 0., 0., 0., 1.],
                            [1., 1., 0., 0., 0., 0., 0., 1.],
                            [1., 2., 0., 0., 0., 0., 0., 1.]])
            trajectory = directory / "native_poses.txt"
            np.savetxt(trajectory, raw)
            before = trajectory.read_bytes()
            (directory / "sequence_metrics.json").write_text(json.dumps({
                "sequence": "sequence", "frame_count": 2, "metadata": {}}))
            (directory / "first_window_metric_scale.json").write_text(json.dumps({
                "accepted": True, "local_to_meter": 100., "first_camera_height_local": 1.}))
            info, _ = prepare_cache.prepare_info("VGGT-SLAM", directory, sequence)
            counts = info["native_frame_accounting"]
            self.assertEqual(counts["duplicate_rows"], 1)
            self.assertEqual(counts["duplicate_pose_conflict_frames"], 1)
            self.assertEqual(counts["unique_frame_coverage"], 1.)
            self.assertEqual(trajectory.read_bytes(), before)
            # This is the same dictionary rule used in periodic.baseline.
            by_id = {int(round(row[0])): row for row in np.loadtxt(trajectory, ndmin=2)}
            self.assertEqual(by_id[1][1], 2.)
            raw[-1, 0] = 2
            np.savetxt(trajectory, raw)
            with self.assertRaises(ValueError):
                prepare_cache.prepare_info("VGGT-SLAM", directory, sequence)

    def test_orb_repeated_timestamps_and_missing_frames_follow_replay(self):
        import numpy as np
        with tempfile.TemporaryDirectory(dir=BASE) as name:
            directory = Path(name).resolve()
            self.assertIn(BASE.resolve(), directory.parents)
            sequence = SimpleNamespace(name="sequence", frames=[SimpleNamespace(name=f"f{i}") for i in range(3)])
            raw = np.array([[0., 0., 0., 0., 0., 0., 0., 1.],
                            [1e6, 1., 0., 0., 0., 0., 0., 1.],
                            [1e6, 2., 0., 0., 0., 0., 0., 1.]])
            trajectory = directory / "f_thermal.txt"
            np.savetxt(trajectory, raw)
            before = trajectory.read_bytes()
            (directory / "sequence_metrics.json").write_text(json.dumps({
                "sequence": "sequence", "frame_count": 3, "metadata": {"height_scale": {
                    "scale_m_per_orb_unit": 100., "ground_plane": {"z_ax_by_c": [0., 0., -1.]}}}}))
            info, _ = prepare_cache.prepare_info("ORB-SLAM3", directory, sequence)
            counts = info["native_frame_accounting"]
            self.assertEqual(counts["duplicate_rows"], 1)
            self.assertEqual(counts["duplicate_pose_conflict_frames"], 1)
            self.assertEqual(counts["missing_frame_ids"], [2])
            self.assertEqual(trajectory.read_bytes(), before)
            self.assertEqual(info["raw_sha256"], hashlib.sha256(before).hexdigest())


if __name__ == "__main__":
    unittest.main()
