"""Exact grid-plane segment checks on a closed, inflated occupancy grid."""
import itertools
import math


def _touched_cells(point):
    # A point on a grid plane touches both adjacent cells. At an edge/corner
    # this includes every adjoining cell, so diagonal corner cutting fails.
    choices = []
    for value in point:
        integer = round(value)
        choices.append((integer - 1, integer) if abs(value - integer) <= 1e-9
                       else (math.floor(value),))
    return itertools.product(*choices)


def segment_safe(start, goal, planning_map):
    """Check every cell touched by the whole segment, including endpoints."""
    try:
        if len(start) != 3 or len(goal) != 3:
            return False
        a = [(float(v) - o) / planning_map.resolution
             for v, o in zip(start, planning_map.origin)]
        b = [(float(v) - o) / planning_map.resolution
             for v, o in zip(goal, planning_map.origin)]
        if not all(math.isfinite(v) for v in (*a, *b)):
            return False
        if any(not 0 <= v < n for point in (a, b)
               for v, n in zip(point, planning_map.shape)):
            return False
        times = {0.0, 1.0}
        for x, y in zip(a, b):
            if x != y:
                for plane in range(math.ceil(min(x, y)), math.floor(max(x, y)) + 1):
                    t = (plane - x) / (y - x)
                    if 0 < t < 1:
                        times.add(t)
        times = sorted(times)
        samples = times + [(x + y) / 2 for x, y in zip(times, times[1:])]
        return all(planning_map.is_free(*cell)
                   for t in samples
                   for cell in _touched_cells([x + t * (y - x) for x, y in zip(a, b)]))
    except (ValueError, TypeError, OverflowError):
        return False
