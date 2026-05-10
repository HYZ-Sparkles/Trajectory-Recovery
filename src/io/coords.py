"""
坐标转换模块

- WGS-84 (lon, lat) ↔ UTM 投影坐标 (easting, northing)
- 使用 pyproj 进行精确转换
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger("trajectory_recovery.io.coords")

# 西安位于 UTM zone 49N
_XIAN_UTM_ZONE = 32649
_XIAN_UTM_EPSG = _XIAN_UTM_ZONE  # EPSG:32649 = WGS 84 / UTM zone 49N

_transformer_fwd = None
_transformer_inv = None


def _get_transformer_fwd():
    """获取 WGS-84 → UTM 的变换器（懒加载）"""
    global _transformer_fwd
    if _transformer_fwd is None:
        try:
            from pyproj import Transformer
            _transformer_fwd = Transformer.from_crs(
                "EPSG:4326", f"EPSG:{_XIAN_UTM_EPSG}", always_xy=True
            )
            logger.debug("pyproj Transformer (WGS84->UTM) initialized")
        except ImportError:
            logger.warning("pyproj not available, using approximate UTM conversion")
            _transformer_fwd = False
    return _transformer_fwd if _transformer_fwd is not False else None


def _get_transformer_inv():
    """获取 UTM → WGS-84 的变换器（懒加载）"""
    global _transformer_inv
    if _transformer_inv is None:
        try:
            from pyproj import Transformer
            _transformer_inv = Transformer.from_crs(
                f"EPSG:{_XIAN_UTM_EPSG}", "EPSG:4326", always_xy=True
            )
            logger.debug("pyproj Transformer (UTM->WGS84) initialized")
        except ImportError:
            logger.warning("pyproj not available, using approximate UTM conversion")
            _transformer_inv = False
    return _transformer_inv if _transformer_inv is not False else None


def wgs84_to_utm(lon: float, lat: float) -> tuple[float, float]:
    """
    将 WGS-84 坐标 (经度, 纬度) 转换为 UTM zone 49N 投影坐标 (easting, northing)。
    返回 (x, y)，单位为米。
    """
    tf = _get_transformer_fwd()
    if tf is not None:
        x, y = tf.transform(lon, lat)
        return float(x), float(y)
    else:
        # 近似 UTM 转换（无 pyproj 时的后备方案）
        x, y = _approx_wgs84_to_utm(lon, lat)
        return x, y


def utm_to_wgs84(easting: float, northing: float) -> tuple[float, float]:
    """
    将 UTM zone 49N 投影坐标 (easting, northing) 转换为 WGS-84 (经度, 纬度)。
    返回 (lon, lat)。
    """
    tf = _get_transformer_inv()
    if tf is not None:
        lon, lat = tf.transform(easting, northing)
        return float(lon), float(lat)
    else:
        lon, lat = _approx_utm_to_wgs84(easting, northing)
        return lon, lat


def batch_wgs84_to_utm(coords: np.ndarray) -> np.ndarray:
    """
    批量 WGS-84 → UTM 转换。

    Args:
        coords: shape (N, 2)，每行为 [lon, lat]

    Returns:
        shape (N, 2)，每行为 [easting, northing]（米）
    """
    tf = _get_transformer_fwd()
    if tf is not None:
        lons = coords[:, 0]
        lats = coords[:, 1]
        xs, ys = tf.transform(lons, lats)
        return np.column_stack([xs, ys])
    else:
        return np.array([_approx_wgs84_to_utm(c[0], c[1]) for c in coords])


# ---- 近似 UTM 转换（无 pyproj 时的后备方案）----------------------------

def _approx_wgs84_to_utm(lon: float, lat: float) -> tuple[float, float]:
    """
    简化的 WGS-84 → UTM 近似转换（精度约 1-5 米，仅用于西安地区）。
    """
    # WGS-84 椭球参数
    a = 6378137.0  # 长半轴
    f = 1 / 298.257223563  # 扁率
    e2 = 2 * f - f * f  # 第一偏心率平方
    e2_prime = e2 / (1 - e2)  # 第二偏心率平方

    lon_rad = np.radians(lon)
    lat_rad = np.radians(lat)

    # zone 49N 中央经线 111°E
    lon0 = np.radians(111.0)
    k0 = 0.9996

    N = a / np.sqrt(1 - e2 * np.sin(lat_rad) ** 2)
    T = np.tan(lat_rad) ** 2
    C = e2_prime * np.cos(lat_rad) ** 2
    A = (lon_rad - lon0) * np.cos(lat_rad)

    M = a * (
        (1 - e2 / 4 - 3 * e2 * e2 / 64 - 5 * e2 * e2 * e2 / 256) * lat_rad
        - (3 * e2 / 8 + 3 * e2 * e2 / 32 + 45 * e2 * e2 * e2 / 1024) * np.sin(2 * lat_rad)
        + (15 * e2 * e2 / 256 + 45 * e2 * e2 * e2 / 1024) * np.sin(4 * lat_rad)
        - (35 * e2 * e2 * e2 / 3072) * np.sin(6 * lat_rad)
    )

    x = k0 * N * (A + (1 - T + C) * A**3 / 6 + (5 - 18 * T + T**2 + 72 * C - 58 * e2_prime) * A**5 / 120)
    y = k0 * (M + N * np.tan(lat_rad) * (A**2 / 2 + (5 - T + 9 * C + 4 * C**2) * A**4 / 24 + (61 - 58 * T + T**2 + 600 * C - 330 * e2_prime) * A**6 / 720))

    x += 500000  # false easting
    if lat < 0:
        y += 10000000  # false northing for southern hemisphere

    return float(x), float(y)


def _approx_utm_to_wgs84(easting: float, northing: float) -> tuple[float, float]:
    """
    简化的 UTM → WGS-84 近似转换（与 _approx_wgs84_to_utm 配套）。
    """
    a = 6378137.0
    f = 1 / 298.257223563
    e2 = 2 * f - f * f
    e2_prime = e2 / (1 - e2)
    k0 = 0.9996

    x = easting - 500000
    y = northing

    M = y / k0
    mu = M / (a * (1 - e2 / 4 - 3 * e2 * e2 / 64 - 5 * e2 * e2 * e2 / 256))

    e1 = (1 - np.sqrt(1 - e2)) / (1 + np.sqrt(1 - e2))

    lat_rad = mu + (3 * e1 / 2 - 27 * e1**3 / 32) * np.sin(2 * mu) \
        + (21 * e1**2 / 16 - 55 * e1**4 / 32) * np.sin(4 * mu) \
        + (151 * e1**3 / 96) * np.sin(6 * mu)

    N1 = a / np.sqrt(1 - e2 * np.sin(lat_rad) ** 2)
    T1 = np.tan(lat_rad) ** 2
    C1 = e2_prime * np.cos(lat_rad) ** 2
    D = x / (N1 * k0)

    lat = lat_rad - (N1 * np.tan(lat_rad) / (a / (1 - f) * k0)) * (
        D**2 / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1**2 - 9 * e2_prime) * D**4 / 24
        + (61 + 90 * T1 + 298 * C1 + 45 * T1**2 - 252 * e2_prime - 3 * C1**2) * D**6 / 720
    )

    lon_rad = np.radians(111.0) + (D - (1 + 2 * T1 + C1) * D**3 / 6
        + (5 - 2 * C1 + 28 * T1 - 3 * C1**2 + 8 * e2_prime + 24 * T1**2) * D**5 / 120) / np.cos(lat_rad)

    return float(np.degrees(lon_rad)), float(np.degrees(lat))
