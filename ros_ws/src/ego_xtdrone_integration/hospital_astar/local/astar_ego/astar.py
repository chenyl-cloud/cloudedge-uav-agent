"""Standard 26-neighbour A*: f = g + admissible Euclidean h.

Written from the public caller/JSON contracts and grid data only. No private
A* source or private compiled implementation is included or invoked.
"""
import functools
import heapq
import itertools
import math
import time

from astar_global.path_safety import segment_safe
from astar_global.planning_map import DEFAULT, PlanningMap


class AStarPlanner:
    def __init__(self, directory=DEFAULT, *, allow_partial_acceptance=False, map_=None):
        self.map = map_ if map_ is not None else PlanningMap(
            directory, allow_partial_acceptance=allow_partial_acceptance)

    def plan(self, start, goal, *, max_expansions=3000000, timeout_s=30.0):
        begin = time.perf_counter()
        expanded = 0
        base = {'frame': 'world', 'units': 'metres',
                'resolution': self.map.resolution,
                'map_sha256': self.map.metadata['map_sha256'],
                'partial_map_acceptance': self.map.partial_map_acceptance}

        def failure(reason):
            return {**base, 'status': 'failed', 'reason': reason, 'expanded': expanded,
                    'world_path': [], 'grid_path': [], 'total_seconds': time.perf_counter() - begin}

        if (type(max_expansions) is not int or max_expansions <= 0 or
                not isinstance(timeout_s, (float, int)) or
                not math.isfinite(timeout_s) or timeout_s <= 0):
            return failure('INVALID_SEARCH_LIMIT')

        try:
            start, goal = list(map(float, start)), list(map(float, goal))
            if len(start) != 3 or len(goal) != 3 or not all(map(math.isfinite, start + goal)):
                return failure('INVALID_ENDPOINT')
            first, last = self.map.world_to_grid(*start), self.map.world_to_grid(*goal)
        except (TypeError, ValueError, OverflowError):
            return failure('INVALID_ENDPOINT')
        for point, index, name in [(start, first, 'START'), (goal, last, 'GOAL')]:
            if any(not 0 <= v < n for v, n in zip(index, self.map.shape)):
                return failure(name + '_OUTSIDE_DOMAIN')
            if not self.map.is_free(*index) or not segment_safe(point, point, self.map):
                return failure(name + '_BLOCKED')
        if not segment_safe(start, self.map.grid_to_world(*first), self.map):
            return failure('START_CONNECTOR_UNSAFE')
        if not segment_safe(self.map.grid_to_world(*last), goal, self.map):
            return failure('GOAL_CONNECTOR_UNSAFE')

        @functools.lru_cache(maxsize=None)
        def free(cell):
            return self.map.is_free(*cell)

        moves = []
        for delta in itertools.product((-1, 0, 1), repeat=3):
            if delta == (0, 0, 0):
                continue
            axes = [i for i, v in enumerate(delta) if v]
            touched = [tuple(delta[i] if i in selected else 0 for i in range(3))
                       for count in range(1, len(axes) + 1)
                       for selected in itertools.combinations(axes, count)]
            moves.append((delta, math.sqrt(sum(v*v for v in delta)), touched))
        counter = itertools.count()
        heuristic = lambda cell: math.dist(cell, last)
        frontier = [(heuristic(first), heuristic(first), next(counter), 0.0, first)]
        costs, parent = {first: 0.0}, {}
        while frontier:
            if time.perf_counter() - begin > timeout_s:
                return failure('SEARCH_TIMEOUT')
            _, _, _, cost, current = heapq.heappop(frontier)
            if cost != costs[current]:
                continue
            expanded += 1
            if current == last:
                cells = [last]
                while cells[-1] != first:
                    cells.append(parent[cells[-1]])
                cells.reverse()
                # Retain exact endpoints plus cell centres, matching the documented
                # route shape. Projection and independent safety checks happen in
                # the existing integration generator, not in the search algorithm.
                points = [start] + [list(self.map.grid_to_world(*cell)) for cell in cells] + [goal]
                if not all(segment_safe(a, b, self.map) for a, b in zip(points, points[1:])):
                    return failure('SEGMENT_UNSAFE')
                duration = time.perf_counter() - begin
                return {**base, 'status': 'success', 'start': start, 'goal': goal,
                        'world_path': points, 'grid_path': [list(c) for c in cells],
                        'length_m': sum(math.dist(a, b) for a, b in zip(points, points[1:])),
                        'expanded': expanded, 'search_seconds': duration, 'total_seconds': duration}
            if expanded >= max_expansions:
                return failure('SEARCH_LIMIT')
            for delta, length, touched in moves:
                if not all(free(tuple(a+b for a, b in zip(current, offset))) for offset in touched):
                    continue
                neighbour = tuple(a+b for a, b in zip(current, delta))
                trial = cost + length
                if trial < costs.get(neighbour, math.inf):
                    costs[neighbour], parent[neighbour] = trial, current
                    h = heuristic(neighbour)
                    heapq.heappush(frontier, (trial+h, h, next(counter), trial, neighbour))
        return failure('NO_PATH')
