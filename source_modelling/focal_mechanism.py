"""Nodal plane selection and tectonic type classification for CMT solutions.

The fault plane of a centroid moment tensor (CMT) solution is chosen by
scoring both nodal planes against the nearby mapped faults of a community
fault model (CFM): agreement in strike (with and without
dip direction), dip and rake, and the distance from the plane's up-dip
projection to a similarly oriented mapped trace. A logistic regression
without intercept on the difference of the two planes' misfits gives the
probability that plane 1 is the fault plane, so swapping the planes flips
the answer. The log-odds are scaled by a temperature that decays with
centroid depth, because the mapped crustal faults say less about deeper
events. The weights and temperature are fitted with
``scripts/train_cmt_classifiers.py``. The packaged weights and temperature
were fitted to New Zealand data: GeoNet CMT solutions with picked fault
planes, scored against the New Zealand CFM. A region without its own fit
(see `source_modelling.regions`) uses them.

A nodal plane model can also have a slab angle term (`SlabAngleTerm`),
added to the fault log-odds: on the subduction interface it favours the
plane closer to the Slab2 surface, whatever the faults say. The depth
temperature does not scale it. Both packaged models have the same term,
fitted to interface events outside New Zealand: most of the New Zealand
events typed interface are labelled on the plane further from the slab. The
term therefore lowers the accuracy on the New Zealand labels, from 0.86 to
0.84 with the New Zealand model in grouped cross-validation.

The fault terms are scaled by `fault_term_gate`, ``1 - P(interface)``. The
mapped faults are upper plate faults and say little about which plane
slipped on the interface, so for an event certain to be interface the slab
angle term alone decides. Where there is no slab the gate is 1 and the
fault terms are as fitted. The weights were fitted without the gate
(refitting them with it was no more accurate), and the gate lowers the
accuracy on the New Zealand labels again, to 0.82, for the same reason.

The tectonic type (crustal, subduction interface or intraslab) follows the
CatSep plausibility scores of Haynie et al. (2026) against the Slab2
interface geometry and seismogenic zone depths (Hayes et al. 2018) and the
CRUST1.0 Moho (Laske et al. 2013). The interface score is the product of
ramp functions in the vertical distance to the interface, the depth below
the seismogenic zone and the Kagan angle between the mechanism and
interface slip. The crustal score ramps down from 20 km above to 20 km
below the interface and from the Moho to the slab, and intraslab takes the
remainder.

The slab geometry (`source_modelling.slab2`) and the CRUST1.0 Moho are
global. The fault model and the nodal plane weights belong to a region (see
`source_modelling.regions`); the classifier loads the New Zealand region
(``"nz"``) by default. The ``"global"`` region scores the planes against
the GEM Global Active Faults Database (`source_modelling.active_faults`)
with weights fitted to it; it is less accurate than a regional CFM (about
0.75 against 0.84 for New Zealand events in grouped cross-validation).

`nodal_planes_from_tensor` gives the nodal planes of a moment tensor's best
double couple, for catalogues that publish only the tensor components (in
the Harvard/GCMT convention), and `moment_tensor` is its inverse.

Examples
--------
>>> from source_modelling import focal_mechanism
>>> from source_modelling.community_fault_model import NodalPlane
>>> classifier = focal_mechanism.CMTClassifier.load()
>>> centroid = np.array([-45.1929, 166.83, 22.0])  # lat, lon, depth (km)
>>> nodal_plane_1 = NodalPlane(strike=20, dip=35, rake=79)
>>> nodal_plane_2 = NodalPlane(strike=213, dip=56, rake=98)
>>> classifier.most_likely_nodal_plane(centroid, nodal_plane_1, nodal_plane_2)
NodalPlane(strike=20, dip=35, rake=79)
>>> classifier.tectonic_type(centroid, nodal_plane_1, nodal_plane_2)
<TectonicType.INTERFACE: 'interface'>
"""

from __future__ import annotations

import functools
import json
import warnings
from collections.abc import Sequence
from enum import Enum
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import pyproj
import scipy as sp
import shapely

import source_modelling
from qcore import geo
from source_modelling import regions
from source_modelling.active_faults import ActiveFault
from source_modelling.community_fault_model import (
    CFM_CRS,
    CommunityFault,
    NodalPlane,
)
from source_modelling.crs import (
    check_same_crs,
    projected_to_wgs_depth,
    wgs_depth_to_projected,
    wrap_longitude,
)
from source_modelling.slab2 import DEFAULT_SEISMOGENIC_ZONE, SlabModel, SlabQuery

DEFAULT_CENTROID_DEPTH_KM = 10.0
"""Depth assumed when a centroid is given without a depth."""

FLEX_ZONE_KM = 15.0
"""Half-width of the interface flex zone about the slab surface, and the buffer below the seismogenic zone (Haynie et al. 2026)."""


KAGAN_RAMP = ((30.0, 53.0), (1.0, 0.25))
"""Interface score ramp (`np.interp` points) in the Kagan angle in degrees to interface slip (Haynie et al. 2026, Table 1)."""

CRUSTAL_DEPTH_DIFFERENCE_RAMP = ((-20.0, 20.0), (1.0, 0.0))
"""Crustal score ramp (`np.interp` points) in the depth in km below the slab surface (Haynie et al. 2026, Table 1)."""


FAULT_NEIGHBOURS = 8
"""Number of nearest CFM fault segments used for the strike, dip and rake misfits."""

STRIKE_MATCH_TOLERANCE = 30.0
"""Maximum strike difference for a fault segment to count as a match in the projected trace test."""

MAX_DISTANCE_KM = 100.0
"""Projected trace distances are clipped to this value."""

NODAL_PLANE_FEATURE_NAMES = [
    "cfm_strike_unoriented",
    "cfm_strike_oriented",
    "cfm_dip_misfit",
    "cfm_rake_misfit",
    "log_projected_distance_unoriented",
    "log_projected_distance_oriented",
]
"""Names, in order, of the per-plane misfits used by the nodal plane model."""

SLAB_ANGLE_FEATURE_NAME = "slab_angle"
"""Name of the slab angle term in `CMTClassifier.nodal_plane_contributions`."""


# Licence: see "CRUST1.0 depth to Moho" in LICENCE.
_MOHO_FILE = resources.files(source_modelling) / "data" / "global" / "crust1_moho.npz"


class TectonicType(Enum):
    """Tectonic type of an earthquake."""

    CRUSTAL = "crustal"
    """Shallow crustal (upper plate) earthquake."""

    INTERFACE = "interface"
    """Subduction interface earthquake."""

    SLAB = "slab"
    """Intraslab (including outer-rise) earthquake."""


def _angular_difference(
    a: npt.ArrayLike, b: npt.ArrayLike, period: float = 360.0
) -> npt.NDArray[np.float64]:
    """Smallest absolute difference between angles in degrees with the given period."""
    difference = np.mod(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), period)
    return np.minimum(difference, period - difference)


def _plane_normal(strike: float, dip: float) -> npt.NDArray[np.float64]:
    """Unit normal of a plane in (north, east, down) coordinates (Aki & Richards eq. 4.88)."""
    strike, dip = np.radians(strike), np.radians(dip)
    return np.array(
        [-np.sin(dip) * np.sin(strike), np.sin(dip) * np.cos(strike), -np.cos(dip)]
    )


def _slip_vector(strike: float, dip: float, rake: float) -> npt.NDArray[np.float64]:
    """Unit slip vector of the hanging wall in (north, east, down) coordinates (Aki & Richards eq. 4.88)."""
    strike, dip, rake = np.radians(strike), np.radians(dip), np.radians(rake)
    return np.array(
        [
            np.cos(rake) * np.cos(strike) + np.sin(rake) * np.cos(dip) * np.sin(strike),
            np.cos(rake) * np.sin(strike) - np.sin(rake) * np.cos(dip) * np.cos(strike),
            -np.sin(rake) * np.sin(dip),
        ]
    )


def _principal_axes(plane: NodalPlane) -> npt.NDArray[np.float64]:
    """Rows T, P and B = T x P of a double couple in (north, east, down) coordinates."""
    normal = _plane_normal(plane.strike, plane.dip)
    slip = _slip_vector(plane.strike, plane.dip, plane.rake)
    t_axis = (normal + slip) / np.sqrt(2.0)
    p_axis = (normal - slip) / np.sqrt(2.0)
    return np.stack([t_axis, p_axis, np.cross(t_axis, p_axis)])


MOMENT_TENSOR_COMPONENTS = ("mrr", "mtt", "mpp", "mrt", "mrp", "mtp")
"""The order of the six moment tensor components that `moment_tensor` returns
and `nodal_planes_from_tensor` takes: the Harvard/GCMT convention in (r, t, p)
= (up, south, east) coordinates, which GCMT and USGS publish."""


def _ned_to_rtp(tensor: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The six (up, south, east) components of a (north, east, down) tensor.

    The components are in `MOMENT_TENSOR_COMPONENTS` order (Aki & Richards box 4.4).
    """
    return np.array(
        [
            tensor[2, 2],
            tensor[0, 0],
            tensor[1, 1],
            tensor[0, 2],
            -tensor[1, 2],
            -tensor[0, 1],
        ]
    )


def _rtp_to_ned(components: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """The (north, east, down) tensor of six (up, south, east) components.

    The inverse of `_ned_to_rtp`.
    """
    m_rr, m_tt, m_pp, m_rt, m_rp, m_tp = np.asarray(components, dtype=float)
    return np.array(
        [
            [m_tt, -m_tp, m_rt],
            [-m_tp, m_pp, -m_rp],
            [m_rt, -m_rp, m_rr],
        ]
    )


def _plane_from_normal_and_slip(
    normal: npt.NDArray[np.float64], slip: npt.NDArray[np.float64]
) -> NodalPlane:
    """The nodal plane with a unit normal and slip vector in (north, east, down) coordinates.

    The inverse of `_plane_normal` and `_slip_vector`: the normal is flipped
    to point up (from the footwall into the hanging wall), together with the
    slip, so that the strike follows the right-hand rule.
    """
    if normal[2] > 0:
        normal, slip = -normal, -slip
    dip = np.arccos(np.clip(-normal[2], -1.0, 1.0))
    strike = np.arctan2(-normal[0], normal[1])
    along_strike = np.array([np.cos(strike), np.sin(strike), 0.0])
    # The up-dip direction in the plane, as in `_slip_vector`. The rake comes
    # from both in-plane components, so a horizontal plane has no division by
    # sin(dip).
    up_dip = np.cross(normal, along_strike)
    rake = np.arctan2(slip @ up_dip, slip @ along_strike)
    # A tiny negative strike rounds to 360 under one modulo; the second maps it to 0.
    return NodalPlane(
        float(np.degrees(strike) % 360.0 % 360.0),
        float(np.degrees(dip)),
        float(np.degrees(rake)),
    )


def moment_tensor(plane: NodalPlane) -> npt.NDArray[np.float64]:
    """The unit double-couple moment tensor of a nodal plane.

    The tensor is :math:`\\mathbf{n}\\mathbf{s}^T + \\mathbf{s}\\mathbf{n}^T`
    for the plane normal :math:`\\mathbf{n}` and slip vector
    :math:`\\mathbf{s}` (Aki & Richards 2002, box 4.4), with scalar moment 1.
    Multiply by the scalar moment (N m) for a physical tensor. Either nodal
    plane of a mechanism gives the same tensor.

    Parameters
    ----------
    plane : NodalPlane
        A nodal plane (degrees, Aki & Richards convention).

    Returns
    -------
    npt.NDArray[np.float64]
        The six components ``(m_rr, m_tt, m_pp, m_rt, m_rp, m_tp)`` in
        (r, t, p) = (up, south, east) coordinates, the Harvard/GCMT
        convention (see `MOMENT_TENSOR_COMPONENTS`). In (north, east, down)
        coordinates, m_nn = m_tt, m_ee = m_pp, m_dd = m_rr, m_nd = m_rt,
        m_ed = -m_rp and m_ne = -m_tp.
    """
    normal = _plane_normal(plane.strike, plane.dip)
    slip = _slip_vector(plane.strike, plane.dip, plane.rake)
    return _ned_to_rtp(np.outer(normal, slip) + np.outer(slip, normal))


def nodal_planes_from_tensor(
    tensor: npt.ArrayLike,
) -> tuple[NodalPlane, NodalPlane]:
    """The nodal planes of the best double couple of a moment tensor.

    The planes bisect the tension (T) and pressure (P) axes, the
    eigenvectors of the largest and smallest eigenvalues (Jost & Herrmann
    1989), so the isotropic part, the CLVD part and the scale of the tensor
    do not change them. The inverse of `moment_tensor`.

    Parameters
    ----------
    tensor : npt.ArrayLike
        The six components ``(m_rr, m_tt, m_pp, m_rt, m_rp, m_tp)`` in
        (r, t, p) = (up, south, east) coordinates, the Harvard/GCMT
        convention that GCMT and USGS publish (see
        `MOMENT_TENSOR_COMPONENTS`). Any units.

    Returns
    -------
    tuple[NodalPlane, NodalPlane]
        The two nodal planes in degrees: strike in [0, 360), dip in [0, 90]
        and rake in [-180, 180]. The first has normal (T + P) / sqrt(2), the
        second (T - P) / sqrt(2); neither is singled out as the fault plane.

    Raises
    ------
    ValueError
        If the tensor does not have six components.

    Examples
    --------
    >>> # USGS W-phase solution of the 2015 Illapel earthquake (us20003k7a).
    >>> plane_1, plane_2 = nodal_planes_from_tensor(
    ...     [1.915e21, 3.5e19, -1.949e21, -3.6e19, -2.536e21, 1.19e20]
    ... )
    >>> [round(angle) for angle in plane_1], [round(angle) for angle in plane_2]
    ([353, 19, 83], [180, 71, 92])
    """
    components = np.asarray(tensor, dtype=float)
    if components.shape != (6,):
        raise ValueError(
            f"A moment tensor has six components {MOMENT_TENSOR_COMPONENTS},"
            f" not shape {components.shape}."
        )
    _, eigenvectors = np.linalg.eigh(_rtp_to_ned(components))
    p_axis, t_axis = eigenvectors[:, 0], eigenvectors[:, 2]
    normal = (t_axis + p_axis) / np.sqrt(2.0)
    slip = (t_axis - p_axis) / np.sqrt(2.0)
    return (
        _plane_from_normal_and_slip(normal, slip),
        _plane_from_normal_and_slip(slip, normal),
    )


def kagan_angle(plane_a: NodalPlane, plane_b: NodalPlane) -> float:
    """Kagan angle between two double-couple focal mechanisms.

    The Kagan angle (Kagan 1991) is the smallest rotation taking one
    mechanism's principal axes onto the other's, allowing for the
    symmetries of the double couple. Either nodal plane of a mechanism gives
    the same angle.

    Parameters
    ----------
    plane_a : NodalPlane
        A nodal plane of the first mechanism.
    plane_b : NodalPlane
        A nodal plane of the second mechanism.

    Returns
    -------
    float
        The Kagan angle in degrees, between 0 and 120.
    """
    rotation = sp.spatial.transform.Rotation.from_matrix(
        _principal_axes(plane_a) @ _principal_axes(plane_b).T
    )
    # The double couple is symmetric under half turns about its principal axes.
    symmetries = sp.spatial.transform.Rotation.create_group("D2")
    return float(np.degrees((symmetries * rotation).magnitude().min()))


class MohoModel:
    """Moho depth, interpolated bilinearly from a grid.

    The packaged grid is the global CRUST1.0 depth to Moho (Laske et al.
    2013) at 1 degree cell centres, as shipped with CatSep, wrapped one
    column across the antimeridian (see ``scripts/build_slab2_moho.py``).

    Parameters
    ----------
    lat : npt.NDArray
        Increasing grid latitudes in degrees.
    lon : npt.NDArray
        Increasing grid longitudes in degrees, in any convention.
    depth : npt.NDArray
        Moho depth in km, shape ``(len(lat), len(lon))``.
    """

    def __init__(self, lat: npt.NDArray, lon: npt.NDArray, depth: npt.NDArray):
        """Create a Moho model from a grid.

        Parameters
        ----------
        lat : npt.NDArray
            Increasing grid latitudes in degrees.
        lon : npt.NDArray
            Increasing grid longitudes in degrees, in any convention.
        depth : npt.NDArray
            Moho depth in km, shape ``(len(lat), len(lon))``.
        """
        # Queries are wrapped into the longitudes of the grid.
        self._lon_start = float(lon[0])
        # Outside the grid there is no Moho above the slab.
        self._interpolator = sp.interpolate.RegularGridInterpolator(
            (lat, lon), depth, bounds_error=False, fill_value=np.inf
        )

    @classmethod
    @functools.cache
    def load(cls) -> MohoModel:
        """Load the packaged global CRUST1.0 Moho grid.

        Returns
        -------
        MohoModel
            The loaded Moho model (cached).
        """
        with _MOHO_FILE.open("rb") as handle, np.load(handle) as data:
            return cls(data["lat"], data["lon"], data["depth"])

    def depth(self, lat: float, lon: float) -> float:
        """Moho depth beneath a location.

        Parameters
        ----------
        lat : float
            Latitude in degrees.
        lon : float
            Longitude in degrees (either -180..180 or 0..360).

        Returns
        -------
        float
            Moho depth in km, infinite outside the grid.
        """
        return float(self._interpolator([lat, wrap_longitude(lon, self._lon_start)])[0])


EARTH_RADIUS_KM = 6371.0088
"""Mean radius of the Earth (IUGG), for great-circle distances."""


def _fault_attributes(fault: CommunityFault | ActiveFault) -> tuple[float, float, bool]:
    """Preferred dip and rake (NaN if unknown) and whether the dip direction is known."""
    if isinstance(fault, ActiveFault):
        return fault.dip, fault.rake, bool(np.isfinite(fault.dip_direction))
    return fault.dip_range.pref, fault.rake_range.pref, fault.dip_dir is not None


def _known_weighted_mean(
    weights: npt.NDArray[np.float64], misfits: npt.NDArray[np.float64]
) -> float:
    """Weighted mean of the finite misfits, 0 if there are none.

    The nodal plane model uses the difference of the two planes' misfits,
    so the constant for no known values cancels and says nothing.
    """
    known = np.isfinite(misfits)
    total = weights[known].sum()
    return float(weights[known] @ misfits[known] / total) if total > 0 else 0.0


def _unit_vectors(lon_lat: npt.NDArray) -> npt.NDArray[np.float64]:
    """Unit vectors on the sphere of (longitude, latitude) points in degrees."""
    lon, lat = np.radians(lon_lat[:, 0]), np.radians(lon_lat[:, 1])
    return np.column_stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    )


def _angle_between(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Angle in radians between unit vectors, accurate for small angles."""
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))


def _great_circle_segment_distances(
    point: npt.NDArray[np.float64],
    start: npt.NDArray[np.float64],
    end: npt.NDArray[np.float64],
    normal: npt.NDArray[np.float64],
    has_arc: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]:
    """Great-circle distance in km from a unit vector to each minor arc from start to end.

    The closest point of an arc is the foot of the perpendicular from the
    point to the arc's great circle if that falls inside the arc, else the
    nearer end point.
    """
    sin_offset = normal @ point
    foot = point - sin_offset[:, None] * normal
    inside = (
        has_arc
        & (np.einsum("ij,ij->i", np.cross(start, foot), normal) >= 0.0)
        & (np.einsum("ij,ij->i", np.cross(foot, end), normal) >= 0.0)
    )
    to_end_points = np.minimum(_angle_between(point, start), _angle_between(point, end))
    angle = np.where(
        inside, np.arcsin(np.clip(np.abs(sin_offset), 0.0, 1.0)), to_end_points
    )
    return angle * EARTH_RADIUS_KM


class FaultSegmentIndex:
    """Straight-line segments of mapped fault traces with their attributes.

    Segments keep the orientation of their trace, which the loaders set so
    that the dip direction is strike + 90 (the Aki-Richards convention).
    Points and distances are in the projected CRS of the faults. Faults in
    a geographic CRS (such as the global `source_modelling.active_faults`)
    are measured along great circles on a sphere instead.

    Parameters
    ----------
    faults : Sequence[CommunityFault | ActiveFault]
        Faults to index, all in one CRS. A NaN dip or rake means unknown.

    Raises
    ------
    ValueError
        If the faults do not all have the same CRS.
    """

    def __init__(self, faults: Sequence[CommunityFault | ActiveFault]):
        """Build the index from a list of faults.

        Parameters
        ----------
        faults : Sequence[CommunityFault | ActiveFault]
            Faults to index, all in one CRS. A NaN dip or rake means
            unknown.
        """
        self.crs = check_same_crs(*faults) if faults else CFM_CRS
        """The CRS of the segment points."""
        coords, fault_index = shapely.get_coordinates(
            [fault.trace for fault in faults], return_index=True
        )
        same_fault = fault_index[:-1] == fault_index[1:]
        segment_fault = fault_index[:-1][same_fault]
        self.start = coords[:-1][same_fault]
        """Segment start points in (easting, northing), or (longitude, latitude), in `crs`."""
        self.end = coords[1:][same_fault]
        """Segment end points in (easting, northing), or (longitude, latitude), in `crs`."""
        attributes = np.array(
            [_fault_attributes(fault) for fault in faults], dtype=float
        ).reshape(-1, 3)[segment_fault]
        self.dip = attributes[:, 0]
        """Preferred dip of the parent fault (degrees), NaN if unknown."""
        self.rake = attributes[:, 1]
        """Preferred rake of the parent fault (degrees), NaN if unknown."""
        self.dip_known = attributes[:, 2].astype(bool)
        """Whether the parent fault has a recorded dip direction."""

        if self.crs.is_geographic:
            start_lon_lat, end_lon_lat = self.start, self.end
            self._start_unit = _unit_vectors(self.start)
            self._end_unit = _unit_vectors(self.end)
            normal = np.cross(self._start_unit, self._end_unit)
            normal_length = np.linalg.norm(normal, axis=1)
            # Zero-length segments are measured from their end points only.
            self._has_arc = normal_length > 1e-12
            self._normal = normal / np.where(self._has_arc, normal_length, 1.0)[:, None]
            midpoint = self._start_unit + self._end_unit
            self._midpoint_unit = (
                midpoint / np.maximum(np.linalg.norm(midpoint, axis=1), 1e-12)[:, None]
            )
            self._half_length = _angle_between(self._start_unit, self._end_unit) / 2
        else:
            start_lon_lat = projected_to_wgs_depth(self.start, self.crs)[:, ::-1]
            end_lon_lat = projected_to_wgs_depth(self.end, self.crs)[:, ::-1]
        forward_azimuth, _, _ = pyproj.Geod(ellps="WGS84").inv(
            start_lon_lat[:, 0],
            start_lon_lat[:, 1],
            end_lon_lat[:, 0],
            end_lon_lat[:, 1],
        )
        self.strike = np.asarray(forward_azimuth) % 360.0
        """Strike of each segment (degrees)."""

    def _distances(
        self, lat: float, lon: float, nearest: int, cutoff_km: float = 0.0
    ) -> npt.NDArray[np.float64]:
        """Distance in km from a point to every segment.

        Segments in a geographic CRS that can be neither among the
        ``nearest`` closest nor within ``cutoff_km`` get infinity: a
        segment is within its half-length of its midpoint, which bounds
        its distance without the exact calculation.
        """
        if self.crs.is_geographic:
            point = _unit_vectors(np.array([[lon, lat]]))[0]
            to_midpoint = np.arccos(np.clip(self._midpoint_unit @ point, -1.0, 1.0))
            upper = to_midpoint + self._half_length
            bound = max(
                np.partition(upper, nearest - 1)[nearest - 1]
                if len(upper) >= nearest
                else np.inf,
                cutoff_km / EARTH_RADIUS_KM,
            )
            # The tolerance covers the rounding of arccos near zero.
            candidates = np.flatnonzero(to_midpoint - self._half_length <= bound + 1e-6)
            distances = np.full(len(upper), np.inf)
            distances[candidates] = _great_circle_segment_distances(
                point,
                self._start_unit[candidates],
                self._end_unit[candidates],
                self._normal[candidates],
                self._has_arc[candidates],
            )
            return distances
        point = wgs_depth_to_projected(np.array([lat, lon]), self.crs)[:2]
        direction = self.end - self.start
        offset = point - self.start
        length_sq = np.maximum(np.einsum("ij,ij->i", direction, direction), 1e-9)
        t = np.clip(np.einsum("ij,ij->i", offset, direction) / length_sq, 0.0, 1.0)
        projection = self.start + t[:, None] * direction
        return np.linalg.norm(point - projection, axis=1) / 1000.0

    def plane_misfits(
        self, lat: float, lon: float, depth: float, plane: NodalPlane
    ) -> npt.NDArray[np.float64]:
        """Misfits of a nodal plane against the nearby mapped faults.

        Parameters
        ----------
        lat : float
            Centroid latitude in degrees.
        lon : float
            Centroid longitude in degrees.
        depth : float
            Centroid depth in km.
        plane : NodalPlane
            The nodal plane.

        Returns
        -------
        npt.NDArray[np.float64]
            Misfits in `NODAL_PLANE_FEATURE_NAMES` order. Smaller values mean
            a better match.
        """
        return self._plane_misfits(self._neighbours(lat, lon), lat, lon, depth, plane)

    def misfit_difference(
        self,
        lat: float,
        lon: float,
        depth: float,
        plane_1: NodalPlane,
        plane_2: NodalPlane,
    ) -> npt.NDArray[np.float64]:
        """Misfits of one nodal plane minus those of the other.

        Equal to ``plane_misfits(..., plane_1) - plane_misfits(..., plane_2)``,
        with one search for the faults nearest the centroid.

        Parameters
        ----------
        lat : float
            Centroid latitude in degrees.
        lon : float
            Centroid longitude in degrees.
        depth : float
            Centroid depth in km.
        plane_1 : NodalPlane
            The first nodal plane.
        plane_2 : NodalPlane
            The second nodal plane.

        Returns
        -------
        npt.NDArray[np.float64]
            Misfit differences in `NODAL_PLANE_FEATURE_NAMES` order.
        """
        neighbours = self._neighbours(lat, lon)
        return self._plane_misfits(
            neighbours, lat, lon, depth, plane_1
        ) - self._plane_misfits(neighbours, lat, lon, depth, plane_2)

    def _neighbours(
        self, lat: float, lon: float
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.float64]]:
        """The `FAULT_NEIGHBOURS` segments nearest a point and their weights."""
        distances = self._distances(lat, lon, FAULT_NEIGHBOURS)
        nearest = np.argsort(distances)[:FAULT_NEIGHBOURS]
        weights = 1.0 / (distances[nearest] + 2.0)
        return nearest, weights / weights.sum()

    def _strike_misfits(
        self, segments: npt.NDArray[np.intp], plane: NodalPlane
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Unoriented and oriented strike misfits of a plane against some segments."""
        strike = self.strike[segments]
        unoriented = _angular_difference(strike, plane.strike, 180.0)
        # Faults with unknown dip direction only constrain the unoriented strike.
        oriented = np.where(
            self.dip_known[segments],
            _angular_difference(strike, plane.strike),
            unoriented,
        )
        return unoriented, oriented

    def _plane_misfits(
        self,
        neighbours: tuple[npt.NDArray[np.intp], npt.NDArray[np.float64]],
        lat: float,
        lon: float,
        depth: float,
        plane: NodalPlane,
    ) -> npt.NDArray[np.float64]:
        """`plane_misfits` given the centroid's `_neighbours`."""
        nearest, weights = neighbours
        unoriented, oriented = self._strike_misfits(nearest, plane)

        # Project the plane up-dip to the surface and find the nearest
        # similarly striking trace.
        surface_lat, surface_lon = geo.ll_shift(
            lat,
            lon,
            depth / np.tan(np.radians(max(plane.dip, 5.0))),
            (plane.strike - 90.0) % 360.0,
        )
        surface_distances = self._distances(
            surface_lat, surface_lon, 1, MAX_DISTANCE_KM
        )
        # Only segments with a finite distance can match.
        candidates = np.flatnonzero(np.isfinite(surface_distances))
        surface_distances = surface_distances[candidates]
        candidate_unoriented, candidate_oriented = self._strike_misfits(
            candidates, plane
        )

        def projected_distance(strike_misfit: npt.NDArray[np.float64]) -> float:
            matches = surface_distances[strike_misfit < STRIKE_MATCH_TOLERANCE]
            return float(np.log1p(min(matches.min(initial=np.inf), MAX_DISTANCE_KM)))

        return np.array(
            [
                weights @ unoriented,
                weights @ oriented,
                _known_weighted_mean(weights, np.abs(self.dip[nearest] - plane.dip)),
                _known_weighted_mean(
                    weights, _angular_difference(self.rake[nearest], plane.rake)
                ),
                projected_distance(candidate_unoriented),
                projected_distance(candidate_oriented),
            ]
        )


def _parse_centroid(centroid: npt.ArrayLike) -> tuple[float, float, float]:
    """Split a (lat, lon[, depth_km]) centroid, warning if the depth is missing.

    A non-finite depth (e.g. NaN from a catalogue) counts as missing.
    """
    centroid = np.asarray(centroid, dtype=float).ravel()
    if centroid.size not in (2, 3):
        raise ValueError("Centroid must be (lat, lon) or (lat, lon, depth_km).")
    if not np.all(np.isfinite(centroid[:2])):
        raise ValueError("Centroid latitude and longitude must be finite.")
    if centroid.size == 2 or not np.isfinite(centroid[2]):
        warnings.warn(
            "Centroid given without depth; assuming "
            f"{DEFAULT_CENTROID_DEPTH_KM} km. Pass (lat, lon, depth_km) for "
            "a reliable classification.",
            stacklevel=3,
        )
        return float(centroid[0]), float(centroid[1]), DEFAULT_CENTROID_DEPTH_KM
    return float(centroid[0]), float(centroid[1]), float(centroid[2])


def tectonic_type_probabilities(
    depth: float,
    slab_depth: float,
    seismogenic_depth: float = DEFAULT_SEISMOGENIC_ZONE.depth,
    subduction_kagan_angle: float | None = None,
    moho_depth: float = np.inf,
) -> dict[TectonicType, float]:
    """Tectonic type plausibility scores by CatSep (Haynie et al. 2026, eqs. 3-5).

    Events outside the slab footprint are crustal. Inside it, the interface
    score is the product of a flex score (1 within `FLEX_ZONE_KM` of the
    slab surface; in the mantle wedge, ramping from 0 at the Moho to 0.4 at
    the top of the flex zone), a ramp from 1 at the seismogenic zone depth
    to 0 `FLEX_ZONE_KM` below it, and `KAGAN_RAMP`. The crustal score is the
    remainder scaled by `CRUSTAL_DEPTH_DIFFERENCE_RAMP` and a ramp from 1 at
    the Moho to 0 at the slab surface. Intraslab takes what is left.

    Parameters
    ----------
    depth : float
        Centroid depth in km.
    slab_depth : float
        Depth of the slab surface in km beneath the centroid, NaN outside
        the slab footprint.
    seismogenic_depth : float, optional
        Depth in km of the deep limit of the seismogenic zone.
    subduction_kagan_angle : float | None, optional
        Kagan angle in degrees between the event's mechanism and interface
        slip, None without a focal mechanism.
    moho_depth : float, optional
        Moho depth in km. The default (no Moho) extends the crust down to
        the slab surface, leaving no mantle wedge.

    Returns
    -------
    dict[TectonicType, float]
        Score of each tectonic type, summing to 1.
    """
    if np.isnan(slab_depth):
        return {
            TectonicType.CRUSTAL: 1.0,
            TectonicType.INTERFACE: 0.0,
            TectonicType.SLAB: 0.0,
        }
    flex_top = slab_depth - FLEX_ZONE_KM
    # Below the seismogenic zone the seismogenic ramp is already zero, so
    # CatSep's extra depth conditions on the flex zone change nothing.
    if flex_top <= depth <= slab_depth + FLEX_ZONE_KM:
        flex = 1.0
    elif moho_depth <= depth < flex_top:
        flex = np.interp(depth, [moho_depth, flex_top], [0.0, 0.4])
    else:
        flex = 0.0
    seismogenic = np.interp(
        depth, [seismogenic_depth, seismogenic_depth + FLEX_ZONE_KM], [1.0, 0.0]
    )
    kagan = (
        1.0
        if subduction_kagan_angle is None
        else np.interp(subduction_kagan_angle, *KAGAN_RAMP)
    )
    interface = float(flex * seismogenic * kagan)
    # Below a Moho that is itself below the slab, the score is 0.
    above_moho = (
        1.0
        if depth <= moho_depth
        else np.interp(depth, [moho_depth, max(moho_depth, slab_depth)], [1.0, 0.0])
    )
    crustal = float(
        (1.0 - interface)
        * np.interp(depth - slab_depth, *CRUSTAL_DEPTH_DIFFERENCE_RAMP)
        * above_moho
    )
    return {
        TectonicType.CRUSTAL: crustal,
        TectonicType.INTERFACE: interface,
        TectonicType.SLAB: 1.0 - interface - crustal,
    }


def depth_temperature(
    depth: npt.ArrayLike, scale: float, depth_rate: float
) -> npt.NDArray[np.float64]:
    """Multiplier on the nodal plane log-odds, ``scale * exp(-depth_rate * depth)``.

    Parameters
    ----------
    depth : npt.ArrayLike
        Centroid depth in km.
    scale : float
        Multiplier at the surface.
    depth_rate : float
        Decay rate per km of depth; positive values make deeper
        predictions less confident.

    Returns
    -------
    npt.NDArray[np.float64]
        The log-odds multiplier at each depth.
    """
    return scale * np.exp(-depth_rate * np.asarray(depth, dtype=float))


def fault_term_gate(interface_probability: float) -> float:
    """Multiplier on the fault terms of the nodal plane log-odds, ``1 - P(interface)``.

    The mapped faults are upper plate faults, so they say little about which
    plane slipped on the subduction interface. Intraslab events are not on
    them either, but the fault terms still pick their planes better than
    chance, and nothing else does, so they keep the fault terms: gating by
    P(crustal) instead lowers the grouped cross-validation accuracy on the
    New Zealand events typed intraslab from 0.79 to 0.59.

    Parameters
    ----------
    interface_probability : float
        Probability that the event is an interface earthquake.

    Returns
    -------
    float
        The multiplier, 1 where there is no slab.
    """
    return 1.0 - interface_probability


class SlabAngleTerm(NamedTuple):
    """The slab angle term of a nodal plane model.

    It adds ``weight * slab_angle_difference(..., match_width)`` to the
    log-odds that plane 1 is the fault plane.
    """

    weight: float
    """Log-odds per degree of angle to the slab; negative favours the plane closer to it."""

    match_width: float
    """Width in degrees of the mechanism match (see `slab_angle_difference`)."""


def slab_angle_difference(
    slab: SlabQuery,
    interface_probability: float,
    plane_1: NodalPlane,
    plane_2: NodalPlane,
    match_width: float,
) -> float:
    """Angle of plane 1 to the slab minus that of plane 2, scaled to interface slip.

    The angle is between the normals of the plane and the slab surface. The
    difference is scaled by the interface probability and by how well the
    mechanism matches interface slip, ``exp(-(m / match_width)**2 / 2)``.
    Here m is the misfit of the better plane: the larger of its angle to the
    slab and the angle of its slip vector to interface slip. The match is
    needed because events can be typed interface by location alone, for
    example normal faulting near the trench.

    Parameters
    ----------
    slab : SlabQuery
        The slab surface at the centroid.
    interface_probability : float
        Probability that the event is an interface earthquake.
    plane_1 : NodalPlane
        The first nodal plane.
    plane_2 : NodalPlane
        The second nodal plane.
    match_width : float
        Width of the mechanism match in degrees, infinite for no match.

    Returns
    -------
    float
        The scaled difference in degrees, 0 without a slab. Swapping the
        planes flips its sign.
    """
    if not slab.present:
        return 0.0
    slab_normal = _plane_normal(slab.strike, slab.dip)
    interface_slip = _slip_vector(slab.strike, slab.dip, slab.seismogenic_zone.rake)

    # The angles of the plane to the slab and of its slip to interface slip.
    def slab_misfits(plane: NodalPlane) -> tuple[float, float]:
        normal = _plane_normal(plane.strike, plane.dip)
        slip = _slip_vector(*plane)
        # (normal, slip) and (-normal, -slip) are the same mechanism. Take the
        # normal on the slab normal's side, so that a plane that steepens
        # through the vertical does not reverse its slip.
        if normal @ slab_normal < 0:
            normal, slip = -normal, -slip
        return (
            float(np.degrees(_angle_between(normal, slab_normal))),
            float(np.degrees(_angle_between(slip, interface_slip))),
        )

    misfits_1, misfits_2 = slab_misfits(plane_1), slab_misfits(plane_2)
    mechanism_misfit = min(max(misfits_1), max(misfits_2))
    mechanism_match = float(np.exp(-0.5 * (mechanism_misfit / match_width) ** 2))
    return interface_probability * mechanism_match * (misfits_1[0] - misfits_2[0])


class CMTClassifier:
    """Nodal plane selection and tectonic type classification for CMT solutions.

    Parameters
    ----------
    segments : FaultSegmentIndex
        Indexed CFM fault segments.
    slab_model : SlabModel
        Subduction interface geometry.
    weights : npt.NDArray[np.float64]
        Logistic regression weights on the plane 1 - plane 2 misfit
        differences, in `NODAL_PLANE_FEATURE_NAMES` order.
    temperature_scale : float, optional
        Log-odds multiplier at the surface (see `depth_temperature`).
    temperature_depth_rate : float, optional
        Decay rate of the log-odds multiplier per km of centroid depth.
    moho_model : MohoModel | None, optional
        Moho depth for the tectonic type, None for no Moho.
    slab_angle_term : SlabAngleTerm | None, optional
        Slab angle term of the nodal plane model, None for none.
    """

    def __init__(
        self,
        segments: FaultSegmentIndex,
        slab_model: SlabModel,
        weights: npt.NDArray[np.float64],
        temperature_scale: float = 1.0,
        temperature_depth_rate: float = 0.0,
        moho_model: MohoModel | None = None,
        slab_angle_term: SlabAngleTerm | None = None,
    ):
        """Create a classifier.

        Parameters
        ----------
        segments : FaultSegmentIndex
            Indexed CFM fault segments.
        slab_model : SlabModel
            Subduction interface geometry.
        weights : npt.NDArray[np.float64]
            Logistic regression weights on the plane 1 - plane 2 misfit
            differences, in `NODAL_PLANE_FEATURE_NAMES` order.
        temperature_scale : float, optional
            Log-odds multiplier at the surface (see `depth_temperature`).
        temperature_depth_rate : float, optional
            Decay rate of the log-odds multiplier per km of centroid depth.
        moho_model : MohoModel | None, optional
            Moho depth for the tectonic type, None for no Moho.
        slab_angle_term : SlabAngleTerm | None, optional
            Slab angle term of the nodal plane model, None for none.
        """
        self.segments = segments
        self.slab_model = slab_model
        self.weights = weights
        self.temperature_scale = temperature_scale
        self.temperature_depth_rate = temperature_depth_rate
        self.moho_model = moho_model
        self.slab_angle_term = slab_angle_term

    @classmethod
    def from_faults(
        cls,
        faults: Sequence[CommunityFault | ActiveFault],
        nodal_plane_model_file: Path | Traversable,
    ) -> CMTClassifier:
        """Build the classifier for a list of faults and a nodal plane model.

        The weights must suit the fault model: the New Zealand weights are
        overconfident with the GAF-DB. Take the file from the region the
        faults belong to, for example
        ``regions.get_region("global").nodal_plane_model_path`` for
        `source_modelling.active_faults.load_active_faults`.

        Parameters
        ----------
        faults : Sequence[CommunityFault | ActiveFault]
            Faults to index.
        nodal_plane_model_file : Path | Traversable
            JSON nodal plane model: weights, depth temperature and
            optionally the slab angle term. The slab and Moho grids are
            global.

        Returns
        -------
        CMTClassifier
            The classifier.

        Raises
        ------
        ValueError
            If the nodal plane model has other features than
            `NODAL_PLANE_FEATURE_NAMES`.
        """
        with nodal_plane_model_file.open("r") as handle:
            model = json.load(handle)
        if model["feature_names"] != NODAL_PLANE_FEATURE_NAMES:
            raise ValueError(
                f"Nodal plane model {nodal_plane_model_file} does not match the"
                " features."
            )
        slab_angle = model.get("slab_angle")
        return cls(
            FaultSegmentIndex(faults),
            SlabModel.load(),
            np.asarray(model["weights"], dtype=float),
            model["temperature"]["scale"],
            model["temperature"]["depth_rate"],
            MohoModel.load(),
            None if slab_angle is None else SlabAngleTerm(**slab_angle),
        )

    @classmethod
    def load(
        cls, region: str = regions.DEFAULT_REGION, fallback: str | None = None
    ) -> CMTClassifier:
        """Load the classifier with the fault model and nodal plane model of a region.

        Parameters
        ----------
        region : str, optional
            The region key (see `source_modelling.regions`), ``"nz"`` by
            default.
        fallback : str | None, optional
            The key of the region to load if no region has the key
            ``region``, for example ``"global"``. None (the default) to
            raise instead (see `source_modelling.regions.get_region`).

        Returns
        -------
        CMTClassifier
            The loaded classifier (cached per region).
        """
        return cls._load_region(regions.get_region(region, fallback))

    @classmethod
    @functools.cache
    def _load_region(cls, region: regions.Region) -> CMTClassifier:
        """Load the classifier of a region (cached per class and region)."""
        return cls.from_faults(region.load_faults(), region.nodal_plane_model_path)

    def nodal_plane_contributions(
        self,
        centroid: npt.ArrayLike,
        nodal_plane_1: NodalPlane,
        nodal_plane_2: NodalPlane,
    ) -> dict[str, float]:
        """Contribution of each feature to the log-odds that plane 1 is the fault plane.

        Parameters
        ----------
        centroid : npt.ArrayLike
            Centroid as (lat, lon, depth_km). If depth is omitted or NaN a
            default is assumed with a warning.
        nodal_plane_1 : NodalPlane
            First nodal plane.
        nodal_plane_2 : NodalPlane
            Second nodal plane.

        Returns
        -------
        dict[str, float]
            Log-odds contribution of each feature, including the depth
            temperature and, for the fault terms, `fault_term_gate`; they
            sum to the log-odds. Models with a slab angle term have
            `SLAB_ANGLE_FEATURE_NAME` as well as `NODAL_PLANE_FEATURE_NAMES`.
        """
        lat, lon, depth = _parse_centroid(centroid)
        slab, interface_probability = self._slab_and_interface_probability(
            lat, lon, depth, nodal_plane_1, nodal_plane_2
        )
        difference = self.segments.misfit_difference(
            lat, lon, depth, nodal_plane_1, nodal_plane_2
        )
        # Without a slab the interface probability is 0 and the fault terms
        # are as fitted.
        fault_scale = depth_temperature(
            depth, self.temperature_scale, self.temperature_depth_rate
        ) * fault_term_gate(interface_probability)
        contributions = dict(
            zip(
                NODAL_PLANE_FEATURE_NAMES,
                (fault_scale * self.weights * difference).tolist(),
            )
        )
        if self.slab_angle_term is not None:
            weight, match_width = self.slab_angle_term
            # No depth temperature: it says how much the mapped crustal faults
            # tell about deep events, and the interface probability already
            # ends the slab term below the seismogenic zone.
            contributions[SLAB_ANGLE_FEATURE_NAME] = weight * slab_angle_difference(
                slab, interface_probability, nodal_plane_1, nodal_plane_2, match_width
            )
        return contributions

    def _slab_and_interface_probability(
        self,
        lat: float,
        lon: float,
        depth: float,
        plane_1: NodalPlane,
        plane_2: NodalPlane,
    ) -> tuple[SlabQuery, float]:
        """The slab at a centroid and the event's interface probability, with one slab query."""
        slab = self.slab_model.query(lat, lon, depth)
        probabilities = self._tectonic_type_probabilities(
            lat, lon, depth, slab, [plane_1, plane_2]
        )
        return slab, probabilities[TectonicType.INTERFACE]

    def _slab_angle_difference(
        self,
        lat: float,
        lon: float,
        depth: float,
        plane_1: NodalPlane,
        plane_2: NodalPlane,
        match_width: float,
    ) -> float:
        """`slab_angle_difference` at a centroid, with one slab query."""
        slab, interface_probability = self._slab_and_interface_probability(
            lat, lon, depth, plane_1, plane_2
        )
        return slab_angle_difference(
            slab, interface_probability, plane_1, plane_2, match_width
        )

    def nodal_plane_1_probability(
        self,
        centroid: npt.ArrayLike,
        nodal_plane_1: NodalPlane,
        nodal_plane_2: NodalPlane,
    ) -> float:
        """Probability that the first nodal plane is the fault plane.

        Parameters
        ----------
        centroid : npt.ArrayLike
            Centroid as (lat, lon, depth_km). If depth is omitted or NaN a
            default is assumed with a warning.
        nodal_plane_1 : NodalPlane
            First nodal plane.
        nodal_plane_2 : NodalPlane
            Second nodal plane.

        Returns
        -------
        float
            Probability in [0, 1] that `nodal_plane_1` is the fault plane.
        """
        contributions = self.nodal_plane_contributions(
            centroid, nodal_plane_1, nodal_plane_2
        )
        return float(sp.special.expit(np.sum(list(contributions.values()))))

    def most_likely_nodal_plane(
        self,
        centroid: npt.ArrayLike,
        nodal_plane_1: NodalPlane,
        nodal_plane_2: NodalPlane,
    ) -> NodalPlane:
        """Select the nodal plane most likely to be the fault plane.

        Parameters
        ----------
        centroid : npt.ArrayLike
            Centroid as (lat, lon, depth_km). If depth is omitted or NaN a
            default is assumed with a warning.
        nodal_plane_1 : NodalPlane
            First nodal plane.
        nodal_plane_2 : NodalPlane
            Second nodal plane.

        Returns
        -------
        NodalPlane
            The preferred nodal plane.
        """
        probability = self.nodal_plane_1_probability(
            centroid, nodal_plane_1, nodal_plane_2
        )
        return nodal_plane_1 if probability >= 0.5 else nodal_plane_2

    def tectonic_type_probabilities(
        self,
        centroid: npt.ArrayLike,
        nodal_plane_1: NodalPlane | None = None,
        nodal_plane_2: NodalPlane | None = None,
    ) -> dict[TectonicType, float]:
        """Tectonic type scores (see the module-level `tectonic_type_probabilities`).

        Parameters
        ----------
        centroid : npt.ArrayLike
            Centroid as (lat, lon, depth_km). If depth is omitted or NaN a
            default is assumed with a warning.
        nodal_plane_1 : NodalPlane | None, optional
            First nodal plane, None without a focal mechanism.
        nodal_plane_2 : NodalPlane | None, optional
            Second nodal plane, None without a focal mechanism.

        Returns
        -------
        dict[TectonicType, float]
            Score of each tectonic type.
        """
        lat, lon, depth = _parse_centroid(centroid)
        slab = self.slab_model.query(lat, lon, depth)
        # Both planes describe the same mechanism; using both keeps the
        # result symmetric when catalogue rounding makes them disagree.
        planes = [p for p in (nodal_plane_1, nodal_plane_2) if p is not None]
        return self._tectonic_type_probabilities(lat, lon, depth, slab, planes)

    def _tectonic_type_probabilities(
        self,
        lat: float,
        lon: float,
        depth: float,
        slab: SlabQuery,
        planes: Sequence[NodalPlane],
    ) -> dict[TectonicType, float]:
        """`tectonic_type_probabilities` given the slab at the centroid."""
        subduction_kagan_angle = None
        if planes and slab.present:
            interface_slip = NodalPlane(
                slab.strike, slab.dip, slab.seismogenic_zone.rake
            )
            subduction_kagan_angle = min(
                kagan_angle(plane, interface_slip) for plane in planes
            )
        moho_depth = (
            np.inf if self.moho_model is None else self.moho_model.depth(lat, lon)
        )
        return tectonic_type_probabilities(
            depth,
            slab.depth,
            slab.seismogenic_zone.depth,
            subduction_kagan_angle,
            moho_depth,
        )

    def tectonic_type(
        self,
        centroid: npt.ArrayLike,
        nodal_plane_1: NodalPlane | None = None,
        nodal_plane_2: NodalPlane | None = None,
    ) -> TectonicType:
        """Most plausible tectonic type (see `tectonic_type_probabilities`).

        Parameters
        ----------
        centroid : npt.ArrayLike
            Centroid as (lat, lon, depth_km). If depth is omitted or NaN a
            default is assumed with a warning.
        nodal_plane_1 : NodalPlane | None, optional
            First nodal plane, None without a focal mechanism.
        nodal_plane_2 : NodalPlane | None, optional
            Second nodal plane, None without a focal mechanism.

        Returns
        -------
        TectonicType
            The tectonic type.
        """
        probabilities = self.tectonic_type_probabilities(
            centroid, nodal_plane_1, nodal_plane_2
        )
        return max(probabilities, key=probabilities.__getitem__)
