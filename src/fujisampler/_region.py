"""Closed interval and polygon regions, and the entropy maximizer of Eq. 15."""

import numpy as np
from scipy.optimize import brentq
import shapely

from fujisampler._cgf import psi_1, row_max
from fujisampler._multitrait import expected_phi


class _Region:
    """Store a copy of the user's region and a reusable membership test."""

    def __init__(self, k, region):
        if k not in (1, 2):
            raise ValueError("Region sampling supports only K=1 and K=2.")
        message = ("Expected an interval (lo, hi) with finite lo < hi." if k == 1
                   else "Expected a simple polygon of shape (N, 2) with finite vertices.")
        try:
            points = np.array(region, dtype=float, copy=True)
        except (ValueError, TypeError) as exc:
            raise ValueError(message) from exc
        if not np.isfinite(points).all():
            raise ValueError(message)
        self.k = k
        if k == 1:
            if points.shape != (2,) or points[0] >= points[1]:
                raise ValueError(message)
            self.region = tuple(map(float, points))
            self.vertices = points
            return

        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError(message)
        self.polygon = shapely.Polygon(points)
        if not self.polygon.is_valid or self.polygon.area == 0:
            raise ValueError(f"{message} {shapely.is_valid_reason(self.polygon)}")
        shapely.prepare(self.polygon)
        points.setflags(write=False)
        self.region = points
        ring = self.polygon.convex_hull.exterior
        vertices = np.asarray(ring.coords)[:-1]
        self.vertices = vertices if ring.is_ccw else vertices[::-1]

    def contains(self, phi):
        """Test one trait vector or a batch, including edges and vertices."""
        if self.k == 1:
            lo, hi = self.region
            if np.isscalar(phi):
                return bool(lo <= phi <= hi)
            x = np.asarray(phi, dtype=float)
            return (lo <= x) & (x <= hi)
        x = np.asarray(phi, dtype=float)
        if x.shape[-1:] != (2,):
            raise ValueError("Expected a trait vector of length 2 or an (N, 2) array.")
        inside = shapely.intersects_xy(self.polygon, x[..., 0], x[..., 1])
        return bool(inside) if x.ndim == 1 else inside

    def validate_target(self, landscape, target):
        """Exclude boundary targets even if a large finite tilt meets Newton's tolerance."""
        if self.k == 1:
            inside = landscape.contains(float(target))
        else:
            accessible = shapely.MultiPoint(landscape.boundary()).convex_hull
            inside = (accessible.area > 0 and shapely.contains_xy(accessible, *target))
        if not inside:
            raise ValueError("The target must be in the interior of the accessible region.")

    def placement_seed(self, landscape):
        """Find a point inside both the polygon and the accessible region."""
        if self.k == 1:
            return self.optimal_target(landscape)
        accessible = shapely.MultiPoint(landscape.boundary()).convex_hull
        overlap = self.polygon.intersection(accessible)
        if overlap.area == 0:
            raise ValueError("No polygon interior is accessible for target placement.")
        return np.array(overlap.representative_point().coords[0])

    def optimal_target(self, landscape):
        """Maximize F on the hull and verify its first-order optimality condition."""
        if self.k == 1:
            target = float(np.clip(landscape.mean(), *self.region))
            self.validate_target(landscape, target)
            return target

        target = _polygon_target(landscape, self.vertices)
        self.validate_target(landscape, target)
        beta = landscape.beta(target)
        if not abs(np.max((target - self.vertices) @ beta)) <= 1e-7:
            raise ValueError("Could not verify optimality of the polygon target.")
        return target


def _polygon_target(landscape, vertices):
    """Solve Eq. 15 by searching the facing edges of the CCW convex hull.

    The unconstrained maximum is the untilted mean. Otherwise the optimum
    is on an edge facing that mean or at a vertex between two such edges.
    On an edge the tilt must be a positive multiple of its inward normal,
    since grad F = -beta. Solve a scalar alignment problem in that direction.
    """
    mean = landscape.mean()
    edges = np.roll(vertices, -1, axis=0) - vertices
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    facing = np.sum((vertices - mean) * normals, axis=1) > 0
    if not facing.any():
        return mean

    # Facing edges form one contiguous chain, possibly across index zero.
    start = int(np.flatnonzero(facing & ~np.roll(facing, 1))[0])
    left, right = start, start + int(facing.sum())
    while left < right:
        mid = (left + right) // 2
        i = mid % len(vertices)
        v, edge, n = vertices[i], edges[i], normals[i]
        projected = n[0] * landscape._thetas[0] + n[1] * landscape._thetas[1]
        level = v @ n
        if row_max(projected, landscape._logw).sum() <= level:
            raise ValueError("The polygon has no interior achievable target.")

        def residual(t):
            return psi_1(projected, t, landscape._logw) - level

        if residual(0.) >= 0:
            return mean
        upper = 1.
        while residual(upper) < 0:
            upper *= 2
            if not np.isfinite(upper):
                raise ValueError("Could not bracket the tilt on a polygon edge.")
        t = brentq(residual, 0., upper, xtol=1e-14)
        point = expected_phi(landscape._thetas, t * n, landscape._logw)
        fraction = (point - v) @ edge / (edge @ edge)

        # If the line optimum is past an endpoint, concavity places the
        # polygon optimum on that side of the chain. A gap between adjacent
        # edges leaves their shared vertex as the only candidate.
        if fraction < 0:
            right = mid
        elif fraction > 1:
            left = mid + 1
        else:
            return v + fraction * edge
    return vertices[left % len(vertices)].copy()
