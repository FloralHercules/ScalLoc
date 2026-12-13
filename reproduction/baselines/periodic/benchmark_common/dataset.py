from __future__ import annotations

import fnmatch
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS, Transformer
from rasterio.windows import Window
from scipy.spatial.transform import Rotation


from baseline_runtime import repository_root, resource
WORKSPACE_ROOT = repository_root()
DEFAULT_DATASET_ROOT = resource("dataset_root")
DEFAULT_DOP_PATH = resource("reference_map")
DEFAULT_DSM_PATH = resource("dsm_map")


@dataclass(frozen=True)
class CameraCalibration:
    width: int = 1280
    height: int = 1024
    fx: float = 2001.0577474459521
    fy: float = 2001.0577474459521
    cx: float = 640.0
    cy: float = 512.0

    @property
    def matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def to_json(self) -> dict[str, float | int | list[float]]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
        }


THERMAL_CALIBRATION = CameraCalibration()


@dataclass(frozen=True)
class FrameRecord:
    index: int
    number: int
    name: str
    image_path: Path
    timestamp: str
    latitude: float
    longitude: float
    easting: float
    northing: float
    abs_height_m: float
    rel_height_m: float
    pitch_deg: float
    roll_deg: float
    yaw_deg: float

    @property
    def camera_c2w_enu(self) -> np.ndarray:
        return camera_c2w_enu_from_dji(self.yaw_deg, self.pitch_deg, self.roll_deg)


@dataclass(frozen=True)
class SequenceData:
    name: str
    root: Path
    frames: tuple[FrameRecord, ...]
    crs: CRS
    calibration: CameraCalibration = THERMAL_CALIBRATION

    @property
    def motion(self) -> str:
        for value in ("Curve", "Straight", "Orbit"):
            if value in self.name:
                return value
        return "Unknown"

    @property
    def scene(self) -> str:
        return "Urban" if "Urban" in self.name else "Rural" if "Rural" in self.name else "Unknown"

    @property
    def lighting(self) -> str:
        return "Night" if "Night" in self.name else "Day" if "Day" in self.name else "Unknown"


@dataclass(frozen=True)
class RasterCrop:
    image_rgb: np.ndarray
    dsm_m: np.ndarray
    transform: rasterio.Affine
    crs: CRS

    def pixels_to_world(self, pixels_xy: np.ndarray) -> np.ndarray:
        pixels = np.asarray(pixels_xy, dtype=np.float64).reshape(-1, 2)
        cols = pixels[:, 0]
        rows = pixels[:, 1]
        xs = self.transform.c + (cols + 0.5) * self.transform.a + (rows + 0.5) * self.transform.b
        ys = self.transform.f + (cols + 0.5) * self.transform.d + (rows + 0.5) * self.transform.e
        return np.column_stack([xs, ys])

    def sample_xyz(self, pixels_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pixels = np.asarray(pixels_xy, dtype=np.float64).reshape(-1, 2)
        cols = np.rint(pixels[:, 0]).astype(np.int64)
        rows = np.rint(pixels[:, 1]).astype(np.int64)
        valid = (
            (cols >= 0)
            & (rows >= 0)
            & (cols < self.dsm_m.shape[1])
            & (rows < self.dsm_m.shape[0])
        )
        z = np.full(len(pixels), np.nan, dtype=np.float64)
        z[valid] = self.dsm_m[rows[valid], cols[valid]]
        valid &= np.isfinite(z) & (z != 0.0)
        xy = self.pixels_to_world(pixels)
        return np.column_stack([xy, z]), valid


class RasterPair:
    """Windowed GeoTIFF reader that never loads the multi-gigabyte maps at once."""

    def __init__(self, dop_path: str | Path, dsm_path: str | Path):
        self.dop_path = Path(dop_path).resolve()
        self.dsm_path = Path(dsm_path).resolve()
        if not self.dop_path.is_file() or not self.dsm_path.is_file():
            raise FileNotFoundError(f"Missing DOP/DSM: {self.dop_path}, {self.dsm_path}")
        self.dop = rasterio.open(self.dop_path)
        self.dsm = rasterio.open(self.dsm_path)
        if self.dop.crs != self.dsm.crs:
            raise ValueError(f"DOP and DSM CRS differ: {self.dop.crs} vs {self.dsm.crs}")
        if not self.dop.transform.almost_equals(self.dsm.transform):
            raise ValueError("DOP and DSM transforms differ")

    @property
    def crs(self) -> CRS:
        return CRS.from_user_input(self.dop.crs)

    @property
    def gsd_m(self) -> float:
        return float(abs(self.dop.transform.a))

    def close(self) -> None:
        self.dop.close()
        self.dsm.close()

    def __enter__(self) -> "RasterPair":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def crop_centered(self, easting: float, northing: float, size_px: int) -> RasterCrop:
        size_px = int(size_px)
        if size_px <= 0:
            raise ValueError("size_px must be positive")
        row, col = self.dop.index(float(easting), float(northing))
        col_off = int(round(col - size_px / 2))
        row_off = int(round(row - size_px / 2))
        window = Window(col_off, row_off, size_px, size_px)
        dop = self.dop.read(
            indexes=list(range(1, min(self.dop.count, 3) + 1)),
            window=window,
            boundless=True,
            fill_value=0,
        )
        if dop.shape[0] == 1:
            dop = np.repeat(dop, 3, axis=0)
        image_rgb = np.moveaxis(dop[:3], 0, -1)
        dsm = self.dsm.read(1, window=window, boundless=True, fill_value=np.nan).astype(np.float32)
        transform = self.dop.window_transform(window)
        return RasterCrop(image_rgb=image_rgb, dsm_m=dsm, transform=transform, crs=self.crs)


def normalize_angle_deg(value: float) -> float:
    return float((float(value) + 180.0) % 360.0 - 180.0)


def camera_c2w_enu_from_dji(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Convert DJI attitude to an OpenCV-camera-to-ENU rotation matrix."""
    ned_pitch_deg = 90.0 + float(pitch_deg)
    body_to_ned = Rotation.from_euler(
        "ZYX", [float(yaw_deg), ned_pitch_deg, float(roll_deg)], degrees=True
    ).as_matrix()
    ned_to_enu = np.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64
    )
    camera_to_heading = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    return ned_to_enu @ body_to_ned @ camera_to_heading


def dji_yaw_from_camera_c2w_enu(camera_to_enu: np.ndarray) -> float:
    return dji_attitude_from_camera_c2w_enu(camera_to_enu)[0]


def dji_attitude_from_camera_c2w_enu(
    camera_to_enu: np.ndarray,
) -> tuple[float, float, float]:
    ned_to_enu = np.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64
    )
    camera_to_heading = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    body_to_ned = ned_to_enu.T @ np.asarray(camera_to_enu, dtype=np.float64) @ camera_to_heading.T
    yaw, ned_pitch, roll = Rotation.from_matrix(body_to_ned).as_euler("ZYX", degrees=True)
    return (
        normalize_angle_deg(float(yaw)),
        float(ned_pitch) - 90.0,
        normalize_angle_deg(float(roll)),
    )


def footprint_center_utm(frame: FrameRecord) -> tuple[float, float]:
    down_angle = abs(float(frame.pitch_deg))
    if not 0.1 < down_angle < 89.9:
        return frame.easting, frame.northing
    distance = float(frame.rel_height_m) / max(math.tan(math.radians(down_angle)), 1e-9)
    yaw = math.radians(float(frame.yaw_deg))
    return (
        float(frame.easting + math.sin(yaw) * distance),
        float(frame.northing + math.cos(yaw) * distance),
    )


def _utm_crs(latitude: float, longitude: float) -> CRS:
    zone = int((float(longitude) + 180.0) // 6.0) + 1
    epsg = (32600 if latitude >= 0 else 32700) + zone
    return CRS.from_epsg(epsg)


def load_sequence(
    sequence_dir: str | Path,
    *,
    max_frames: int = 0,
    calibration: CameraCalibration = THERMAL_CALIBRATION,
) -> SequenceData:
    root = Path(sequence_dir).resolve()
    csv_path = root / "Thermal_info.csv"
    image_root = root / "Thermal"
    if not csv_path.is_file() or not image_root.is_dir():
        raise FileNotFoundError(f"Expected Thermal_info.csv and Thermal/ under {root}")
    table = pd.read_csv(csv_path)
    required = {
        "num", "filename", "lat", "lon", "abs_height", "rel_height", "pitch", "roll", "yaw"
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")
    if max_frames > 0:
        table = table.iloc[: int(max_frames)]
    if table.empty:
        raise ValueError(f"No frames in {csv_path}")
    crs = _utm_crs(float(table.iloc[0]["lat"]), float(table.iloc[0]["lon"]))
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    frames: list[FrameRecord] = []
    for index, row in table.reset_index(drop=True).iterrows():
        rel = Path(str(row["filename"]).replace("\\", "/"))
        image_path = root / rel
        if not image_path.is_file():
            image_path = image_root / rel.name
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing frame: {image_path}")
        easting, northing = transformer.transform(float(row["lon"]), float(row["lat"]))
        frames.append(
            FrameRecord(
                index=int(index),
                number=int(row["num"]),
                name=image_path.stem,
                image_path=image_path,
                timestamp=str(row.get("date", "")),
                latitude=float(row["lat"]),
                longitude=float(row["lon"]),
                easting=float(easting),
                northing=float(northing),
                abs_height_m=float(row["abs_height"]),
                rel_height_m=float(row["rel_height"]),
                pitch_deg=float(row["pitch"]),
                roll_deg=float(row["roll"]),
                yaw_deg=normalize_angle_deg(float(row["yaw"])),
            )
        )
    return SequenceData(root.name, root, tuple(frames), crs, calibration)


def parse_sequence_selectors(values: Sequence[str] | None) -> list[str]:
    selectors: list[str] = []
    for value in values or []:
        selectors.extend(part.strip() for part in str(value).split(",") if part.strip())
    return selectors


def discover_sequences(
    dataset_root: str | Path,
    selectors: Sequence[str] | None = None,
    *,
    manifest: str | Path | None = None,
    max_sequences: int = 0,
) -> list[Path]:
    root = Path(dataset_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    available = sorted(
        p for p in root.iterdir() if p.is_dir() and (p / "Thermal_info.csv").is_file()
    )
    wanted = parse_sequence_selectors(selectors)
    if manifest:
        payload = json.loads(Path(manifest).read_text(encoding="utf-8-sig"))
        if not isinstance(payload, list):
            raise ValueError("Sequence manifest must be a JSON list")
        wanted.extend(str(item) for item in payload)
    if wanted:
        available = [p for p in available if any(fnmatch.fnmatch(p.name, item) for item in wanted)]
    if max_sequences > 0:
        available = available[: int(max_sequences)]
    if not available:
        raise FileNotFoundError(f"No matching Thermal-UAV sequences under {root}")
    return available


def read_rgb(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
