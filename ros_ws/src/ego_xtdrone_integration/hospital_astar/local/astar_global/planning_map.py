"""Read the documented Hospital NPZ format; no private algorithm source used."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

DEFAULT = Path(__file__).resolve().parent / 'voxels/planning'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PlanningMap:
    """World metres, XYZ array axes, nonzero occupied, exterior blocked.

    The supplied occupancy is already inflated. This reader never changes its
    inflation, domain or acceptance, and never snaps a blocked endpoint free.
    """
    def __init__(self, directory=DEFAULT, *, allow_partial_acceptance=False):
        directory = Path(directory)
        self.metadata = json.loads((directory / 'metadata.json').read_text())
        self.acceptance = json.loads((directory / 'acceptance.json').read_text())
        digest = sha(directory / 'planning_voxel_map.npz')
        if (digest != self.metadata['map_sha256'] or
                digest != self.acceptance['map_sha256']):
            raise ValueError('planning map SHA mismatch')
        if (self.metadata['frame'] != 'world' or
                self.metadata['units'] != 'metres' or
                self.metadata['inflated'] is not True):
            raise ValueError('expected an inflated world/metres planning map')
        self.partial_map_acceptance = not (
            self.acceptance.get('passed') is True and
            self.acceptance.get('safety_acceptance_passed') is True and
            all(value is True for value in self.acceptance.get('checks', {}).values()))
        if self.partial_map_acceptance and not allow_partial_acceptance:
            raise ValueError('planning map acceptance failed')
        with np.load(directory / 'planning_voxel_map.npz', allow_pickle=False) as data:
            self.occupancy = data['occupancy'].copy()
            self.domain = data['planning_domain_mask'].copy()
            self.origin = tuple(float(v) for v in data['origin'])
            self.upper = tuple(float(v) for v in data['upper'])
            self.resolution = float(data['resolution'])
            self.shape = tuple(int(v) for v in data['shape'])
        if (len(self.shape) != 3 or self.occupancy.shape != self.shape or
                self.domain.shape != self.shape or any(n <= 0 for n in self.shape) or
                len(self.origin) != 3 or len(self.upper) != 3 or
                not all(math.isfinite(v) for v in (*self.origin, *self.upper, self.resolution)) or
                self.resolution <= 0 or not np.isfinite(self.occupancy).all() or
                self.domain.dtype != np.bool_):
            raise ValueError('invalid grid data')
        if (list(self.shape) != self.metadata['shape_xyz'] or
                not math.isclose(self.resolution, self.metadata['resolution']) or
                any(not math.isclose(a, b, abs_tol=1e-9)
                    for a, b in zip(self.origin, self.metadata['origin'])) or
                any(not math.isclose(a, b, abs_tol=1e-9)
                    for a, b in zip(self.upper, self.metadata['upper_exclusive'])) or
                any(not math.isclose(self.origin[i] + self.shape[i] * self.resolution,
                                     self.upper[i], abs_tol=1e-9) for i in range(3))):
            raise ValueError('grid geometry disagrees with metadata')

    def world_to_grid(self, x, y, z):
        point = tuple(float(v) for v in (x, y, z))
        if not all(math.isfinite(v) for v in point):
            raise ValueError('nonfinite world point')
        return tuple(math.floor((v - o) / self.resolution)
                     for v, o in zip(point, self.origin))

    def grid_to_world(self, ix, iy, iz):
        return tuple(o + (i + 0.5) * self.resolution
                     for i, o in zip((ix, iy, iz), self.origin))

    def is_free(self, ix, iy, iz):
        index = (ix, iy, iz)
        if any(not isinstance(v, (int, np.integer)) or not 0 <= v < n
               for v, n in zip(index, self.shape)):
            return False
        return bool(self.domain[index] and self.occupancy[index] == 0)
