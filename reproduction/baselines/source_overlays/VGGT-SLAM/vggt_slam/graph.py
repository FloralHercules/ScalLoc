from __future__ import annotations

import numpy as np


class PoseGraph:
    """Pose graph with an optional GTSAM SL(4) optimization backend.

    The NumPy backend stores sequentially composed homographies exactly as
    initialized. With loop closure disabled, the graph is a chain whose
    relative constraints are already satisfied by construction.
    """

    def __init__(self, backend: str = "auto"):
        requested = str(backend).lower()
        if requested not in {"auto", "gtsam", "numpy"}:
            raise ValueError(f"Unsupported graph backend: {backend}")

        self._gtsam = None
        if requested in {"auto", "gtsam"}:
            try:
                import gtsam

                required = ("SL4", "PriorFactorSL4", "BetweenFactorSL4")
                if not all(hasattr(gtsam, name) for name in required):
                    raise ImportError("installed GTSAM build does not expose the SL4 API")
                self._gtsam = gtsam
            except ImportError:
                if requested == "gtsam":
                    raise

        self.backend = "gtsam" if self._gtsam is not None else "numpy"
        self.initialized_nodes: set[int] = set()
        self.num_loop_closures = 0
        self.auto_cal_H_mats: dict[int, np.ndarray] = {}

        if self.backend == "gtsam":
            gtsam = self._gtsam
            self.graph = gtsam.NonlinearFactorGraph()
            self.values = gtsam.Values()
            self.inner_submap_noise = gtsam.noiseModel.Diagonal.Sigmas(
                0.05 * np.ones(15, dtype=float)
            )
            self.intra_submap_noise = gtsam.noiseModel.Diagonal.Sigmas(
                0.05 * np.ones(15, dtype=float)
            )
            self.anchor_noise = gtsam.noiseModel.Diagonal.Sigmas(
                np.full(15, 1e-6, dtype=float)
            )
        else:
            self.graph = []
            self.values: dict[int, np.ndarray] = {}
            self.inner_submap_noise = None
            self.intra_submap_noise = None
            self.anchor_noise = None

    def _key(self, key: int):
        key = int(key)
        if self.backend == "gtsam":
            return self._gtsam.symbol_shorthand.X(key)
        return key

    def add_homography(self, key: int, global_h: np.ndarray) -> None:
        raw_key = int(key)
        if raw_key in self.initialized_nodes:
            print(f"SL4 {raw_key} already exists.")
            return
        matrix = np.asarray(global_h, dtype=np.float64).reshape(4, 4)
        encoded = self._key(raw_key)
        if self.backend == "gtsam":
            self.values.insert(encoded, self._gtsam.SL4(matrix))
        else:
            self.values[encoded] = matrix.copy()
        self.initialized_nodes.add(raw_key)

    def add_between_factor(self, key1: int, key2: int, relative_h: np.ndarray, noise) -> None:
        raw1, raw2 = int(key1), int(key2)
        if raw1 not in self.initialized_nodes or raw2 not in self.initialized_nodes:
            raise ValueError(f"Both poses {raw1} and {raw2} must exist before adding a factor.")
        matrix = np.asarray(relative_h, dtype=np.float64).reshape(4, 4)
        if self.backend == "gtsam":
            self.graph.add(
                self._gtsam.BetweenFactorSL4(
                    self._key(raw1), self._key(raw2), self._gtsam.SL4(matrix), noise
                )
            )
        else:
            self.graph.append(("between", raw1, raw2, matrix.copy()))

    def add_prior_factor(self, key: int, global_h: np.ndarray) -> None:
        raw_key = int(key)
        if raw_key not in self.initialized_nodes:
            raise ValueError(f"Trying to add prior factor for key {raw_key} before its node exists.")
        matrix = np.asarray(global_h, dtype=np.float64).reshape(4, 4)
        if self.backend == "gtsam":
            self.graph.add(
                self._gtsam.PriorFactorSL4(
                    self._key(raw_key), self._gtsam.SL4(matrix), self.anchor_noise
                )
            )
        else:
            self.graph.append(("prior", raw_key, matrix.copy()))

    def get_homography(self, node_id: int) -> np.ndarray:
        raw_key = int(node_id)
        auto_calibration = self.auto_cal_H_mats.get(raw_key, np.eye(4, dtype=np.float64))
        encoded = self._key(raw_key)
        if self.backend == "gtsam":
            matrix = self.values.atSL4(encoded).matrix()
        else:
            matrix = self.values[encoded]
        return auto_calibration @ matrix

    def get_projection_matrix(self, node_id: int) -> np.ndarray:
        return np.linalg.inv(self.get_homography(node_id))

    def optimize(self, verbose: bool = False) -> None:
        if self.backend == "numpy":
            if self.num_loop_closures:
                raise RuntimeError(
                    "NumPy graph backend cannot optimize loop closures; run with max_loops=0"
                )
            if verbose:
                print("NumPy chain graph: constraints already satisfied; optimization skipped")
            return

        gtsam = self._gtsam
        params = gtsam.LevenbergMarquardtParams()
        if verbose:
            params.setVerbosityLM("SUMMARY")
            params.setVerbosity("ERROR")
        print(f"Initial total error: {self.graph.error(self.values):.6f}")
        self.values = gtsam.LevenbergMarquardtOptimizer(
            self.graph, self.values, params
        ).optimize()

    def print_estimates(self) -> None:
        for key in sorted(self.initialized_nodes):
            print(f"Homography {key}:\n{self.get_homography(key)}\n")

    def increment_loop_closure(self) -> None:
        self.num_loop_closures += 1

    def get_num_loops(self) -> int:
        return self.num_loop_closures

    def update_all_homographies(self, map, auto_cal_H_mats) -> None:
        count = 0
        for submap in map.ordered_submaps_by_key():
            if submap.get_lc_status():
                continue
            for pose_num in range(len(submap.poses)):
                node_id = int(submap.get_id() + pose_num)
                self.auto_cal_H_mats[node_id] = np.linalg.inv(auto_cal_H_mats[count])
                count += 1
        assert count == len(auto_cal_H_mats), (
            "Number of auto-calibration homographies does not match number of poses in the map."
        )
