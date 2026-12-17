"""
code/constellation.py
=====================
Walker-delta LEO constellation simulator with visibility-window computation
and time-slotted scheduling.

Dependencies
------------
- Python >= 3.9
- numpy   (sole external dependency)

Classes
-------
Constellation   : container + Walker-delta generator
Satellite       : single satellite with Keplerian propagation
GroundUser      : fixed ground user with lat/lon

Functions
---------
generate_walker_delta()   : factory for Walker-delta constellations
compute_visibility()      : binary visibility matrix over time
get_active_sats()         : per-time-step list of visible satellites
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
MU_EARTH: float = 3.986004418e14          # gravitational parameter  [m^3/s^2]
R_EARTH: float = 6.371e6                  # mean Earth radius        [m]
OMEGA_EARTH: float = 7.2921159e-5         # Earth rotation rate      [rad/s]
DEG: float = np.pi / 180.0


# ===================================================================
# Satellite
# ===================================================================
@dataclass
class Satellite:
    """A single satellite described by classical Keplerian elements.

    Attributes
    ----------
    sat_id : int
        Unique identifier.
    orbit_index : int
        Index of the orbital plane within the constellation.
    sat_in_orbit : int
        Index of this satellite within its orbital plane.
    altitude : float
        Orbital altitude above Earth surface [m].
    inclination : float
        Orbital inclination [rad].
    raan : float
        Right ascension of the ascending node [rad].
    true_anomaly : float
        Reference true anomaly at *epoch* [rad].
    epoch : float
        Reference epoch [s] (default 0).
    """
    sat_id: int
    orbit_index: int
    sat_in_orbit: int
    altitude: float
    inclination: float
    raan: float
    true_anomaly: float
    epoch: float = 0.0

    # -- derived helpers --------------------------------------------------- #
    @property
    def semi_major_axis(self) -> float:
        return R_EARTH + self.altitude

    @property
    def mean_motion(self) -> float:
        return np.sqrt(MU_EARTH / self.semi_major_axis ** 3)

    # -- propagation ------------------------------------------------------- #
    def true_anomaly_at(self, t: float) -> float:
        """True anomaly at time *t* [s] via mean-anomaly propagation."""
        M0 = self.true_anomaly              # approximate M0 ~ nu0
        M = M0 + self.mean_motion * (t - self.epoch)
        return float(M % (2.0 * np.pi))

    def position_orbital(self, nu: float) -> np.ndarray:
        """3-D position in the *orbital plane* frame [m]."""
        a = self.semi_major_axis
        return np.array([a * np.cos(nu), a * np.sin(nu), 0.0])

    def position_eci(self, t: float) -> np.ndarray:
        """3-D position in the *ECI* (Earth-Centered Inertial) frame [m].

        Transformation: r_ECI = R_z(-RAAN) . R_x(-i) . r_orb
        """
        nu = self.true_anomaly_at(t)
        r_orb = self.position_orbital(nu)
        i, omega = self.inclination, self.raan
        ci, si = np.cos(i), np.sin(i)
        cw, sw = np.cos(omega), np.sin(omega)

        # Combined rotation (orbital -> ECI)
        x = cw * r_orb[0] - sw * ci * r_orb[1]
        y = sw * r_orb[0] + cw * ci * r_orb[1]
        z = si * r_orb[1]
        return np.array([x, y, z])

    def position_ecef(self, t: float) -> np.ndarray:
        """3-D position in the *ECEF* (Earth-rotating) frame [m]."""
        r_eci = self.position_eci(t)
        theta = OMEGA_EARTH * t
        ct, st = np.cos(theta), np.sin(theta)
        return np.array([ct * r_eci[0] + st * r_eci[1],
                         -st * r_eci[0] + ct * r_eci[1],
                         r_eci[2]])


# ===================================================================
# GroundUser
# ===================================================================
@dataclass
class GroundUser:
    """A fixed ground terminal described by geodetic latitude/longitude.

    Attributes
    ----------
    user_id : int
        Unique identifier.
    latitude : float
        Geodetic latitude [deg].
    longitude : float
        Geodetic longitude [deg].
    """
    user_id: int
    latitude: float
    longitude: float

    @property
    def position_ecef(self) -> np.ndarray:
        """ECEF position on a spherical Earth [m]."""
        lat = self.latitude * DEG
        lon = self.longitude * DEG
        return np.array([
            R_EARTH * np.cos(lat) * np.cos(lon),
            R_EARTH * np.cos(lat) * np.sin(lon),
            R_EARTH * np.sin(lat),
        ])


# ===================================================================
# Constellation
# ===================================================================
@dataclass
class Constellation:
    """Walker-delta constellation container.

    Parameters
    ----------
    T : int   -- total number of satellites
    P : int   -- number of orbital planes
    F : int   -- phasing factor for inter-plane true-anomaly offset
    """
    T: int
    P: int
    F: int
    altitude: float
    inclination: float
    satellites: List[Satellite] = field(default_factory=list)

    # -- helpers ----------------------------------------------------------- #
    @property
    def sats_per_plane(self) -> int:
        return self.T // self.P

    def all_positions_ecef(self, t: float) -> np.ndarray:
        """(N, 3) array of ECEF positions at time *t* [s]."""
        return np.array([s.position_ecef(t) for s in self.satellites])


# ---------------------------------------------------------------------------
# Factory: Walker-delta generator
# ---------------------------------------------------------------------------
def generate_walker_delta(
    T: int,
    P: int,
    F: int,
    altitude_km: float,
    inclination_deg: float,
) -> Constellation:
    """Create a Walker-delta constellation.

    Parameters
    ----------
    T : int
        Total number of satellites (e.g. 9 for 3x3, 25 for 5x5).
    P : int
        Number of equally-spaced orbital planes.
    F : int
        Phasing factor; inter-plane shift = F * 360 / T  degrees.
    altitude_km : float
        Orbital altitude [km].
    inclination_deg : float
        Orbital inclination [deg].

    Returns
    -------
    Constellation
    """
    if T % P != 0:
        raise ValueError(f"T={T} must be divisible by P={P}")
    alt_m = altitude_km * 1e3
    inc_rad = inclination_deg * DEG
    sph = T // P                       # sats per plane
    delta_phase = 2.0 * np.pi * F / T  # inter-plane true-anomaly offset

    sats: List[Satellite] = []
    sid = 0
    for p in range(P):
        raan = 2.0 * np.pi * p / P
        plane_phase = p * delta_phase
        for s in range(sph):
            nu = 2.0 * np.pi * s / sph + plane_phase
            sats.append(Satellite(
                sat_id=sid, orbit_index=p, sat_in_orbit=s,
                altitude=alt_m, inclination=inc_rad,
                raan=raan, true_anomaly=nu % (2.0 * np.pi),
            ))
            sid += 1
    return Constellation(T=T, P=P, F=F,
                         altitude=alt_m, inclination=inc_rad,
                         satellites=sats)


# ===================================================================
# Visibility computation
# ===================================================================
def compute_visibility(
    constellation: Constellation,
    users: List[GroundUser],
    t_start: float,
    t_end: float,
    dt: float,
    elevation_mask_deg: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int], List[Tuple[float, float]]]]:
    """Compute satellite-to-user visibility over a time interval.

    Parameters
    ----------
    constellation : Constellation
    users : list of GroundUser
    t_start, t_end : float
        Start / end time [s].
    dt : float
        Time step [s].
    elevation_mask_deg : float
        Minimum elevation angle [deg] for a link to count as visible.

    Returns
    -------
    vis_matrix : ndarray, shape (N_steps, N_users, N_sats)
        Binary visibility (1 = visible, 0 = not).
    time_array : ndarray, shape (N_steps,)
        Time stamps [s].
    windows : dict
        ``{(user_id, sat_id): [(t_start, t_end), ...]}`` continuous windows.
    """
    times = np.arange(t_start, t_end, dt)
    n_steps = len(times)
    n_users = len(users)
    n_sats = len(constellation.satellites)

    mask_rad = elevation_mask_deg * DEG
    user_pos = np.array([u.position_ecef for u in users])     # (U, 3)

    vis = np.zeros((n_steps, n_users, n_sats), dtype=np.int8)

    for ti, t in enumerate(times):
        sat_pos = constellation.all_positions_ecef(t)          # (S, 3)
        for ui, up in enumerate(user_pos):
            up_r = np.linalg.norm(up)
            for si, sp in enumerate(sat_pos):
                rho = sp - up
                rho_norm = np.linalg.norm(rho)
                if rho_norm == 0.0:
                    continue
                cos_el = np.dot(rho, up) / (rho_norm * up_r)
                cos_el = np.clip(cos_el, -1.0, 1.0)
                el = np.pi / 2.0 - np.arccos(cos_el)
                if el >= mask_rad:
                    vis[ti, ui, si] = 1

    # -- extract continuous windows per (user, sat) ------------------------ #
    windows: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
    for ui in range(n_users):
        for si in range(n_sats):
            col = vis[:, ui, si]
            starts = np.where(np.diff(col.astype(int)) == 1)[0] + 1
            ends = np.where(np.diff(col.astype(int)) == -1)[0] + 1
            # handle boundary conditions
            if col[0] == 1:
                starts = np.concatenate([[0], starts])
            if col[-1] == 1:
                ends = np.concatenate([ends, [n_steps - 1]])
            ws = [(float(times[a]), float(times[b]))
                  for a, b in zip(starts, ends)]
            if ws:
                windows[(users[ui].user_id, constellation.satellites[si].sat_id)] = ws

    return vis, times, windows


def get_active_sats(
    constellation: Constellation,
    user: GroundUser,
    t: float,
    elevation_mask_deg: float = 10.0,
) -> List[Satellite]:
    """Return satellites visible to *user* at time *t*.

    Parameters
    ----------
    constellation : Constellation
    user : GroundUser
    t : float
        Time [s].
    elevation_mask_deg : float
        Minimum elevation [deg].

    Returns
    -------
    list of Satellite
    """
    mask_rad = elevation_mask_deg * DEG
    up = user.position_ecef
    up_r = np.linalg.norm(up)
    result: List[Satellite] = []
    for sat in constellation.satellites:
        sp = sat.position_ecef(t)
        rho = sp - up
        rho_norm = np.linalg.norm(rho)
        if rho_norm == 0.0:
            continue
        cos_el = np.dot(rho, up) / (rho_norm * up_r)
        cos_el = np.clip(cos_el, -1.0, 1.0)
        el = np.pi / 2.0 - np.arccos(cos_el)
        if el >= mask_rad:
            result.append(sat)
    return result


# ===================================================================
# Quick self-test
# ===================================================================
if __name__ == "__main__":
    rng_seed = 42
    np.random.seed(rng_seed)

    # -- 3x3 Walker-delta -------------------------------------------------- #
    print("=" * 60)
    print("3x3 Walker-delta constellation  (T=9, P=3, F=1)")
    print("=" * 60)
    c33 = generate_walker_delta(T=9, P=3, F=1,
                                altitude_km=600, inclination_deg=86.0)
    print(f"  Satellites : {len(c33.satellites)}")
    print(f"  Altitude   : {c33.altitude / 1e3:.1f} km")
    print(f"  Inclination: {np.degrees(c33.inclination):.1f} deg")
    for s in c33.satellites[:3]:
        r = s.position_eci(0.0)
        print(f"    sat {s.sat_id}: orbit={s.orbit_index}, "
              f"nu0={np.degrees(s.true_anomaly):6.2f} deg, "
              f"|r_ECI(0)|={np.linalg.norm(r) / 1e3:.1f} km")
    print("  ...")

    # -- 5x5 Walker-delta -------------------------------------------------- #
    print()
    print("=" * 60)
    print("5x5 Walker-delta constellation  (T=25, P=5, F=2)")
    print("=" * 60)
    c55 = generate_walker_delta(T=25, P=5, F=2,
                                altitude_km=1000, inclination_deg=53.0)
    print(f"  Satellites : {len(c55.satellites)}")
    print(f"  Altitude   : {c55.altitude / 1e3:.1f} km")

    # -- Visibility -------------------------------------------------------- #
    print()
    print("=" * 60)
    print("Visibility  (3x3, 3 users, 1 orbital period, dt=30 s)")
    print("=" * 60)
    users_3x3 = [
        GroundUser(0, 39.9, 116.4),    # Beijing
        GroundUser(1, 31.2, 121.5),    # Shanghai
        GroundUser(2, -33.9, 151.2),   # Sydney
    ]
    period = 2.0 * np.pi / c33.satellites[0].mean_motion
    vis, times, wins = compute_visibility(
        c33, users_3x3, 0.0, period, dt=30.0, elevation_mask_deg=10.0)
    print(f"  Orbital period : {period:.1f} s")
    print(f"  Time steps     : {len(times)}")
    print(f"  Visibility mat : shape={vis.shape}, "
          f"total links={int(vis.sum())}")
    for ui, u in enumerate(users_3x3):
        n_links = int(vis[:, ui, :].sum())
        best_sat = int(np.argmax(vis[:, ui, :].sum(axis=0)))
        print(f"    user {u.user_id} ({u.latitude:.1f},{u.longitude:.1f}): "
              f"{n_links} sat-step links, "
              f"most-visible sat={best_sat}")
    print(f"  Continuous windows extracted: {len(wins)}")

    # -- get_active_sats at t=0 ------------------------------------------- #
    print()
    active = get_active_sats(c33, users_3x3[0], t=0.0, elevation_mask_deg=10.0)
    print(f"  Active sats for user 0 at t=0: {[s.sat_id for s in active]}")

    # -- active sats over time for user 0 ---------------------------------- #
    print()
    for t_frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        t_check = t_frac * period
        act = get_active_sats(c33, users_3x3[0], t_check, 10.0)
        print(f"    t={t_frac:.2f}T  active={[s.sat_id for s in act]}")

    print()
    print("[constellation.py] OK")
