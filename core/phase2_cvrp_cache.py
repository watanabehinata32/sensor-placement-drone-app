"""同一問題内の走行行列・固定順巡回を、バイト上限付きで再利用する。"""
from collections import OrderedDict
from copy import copy
from dataclasses import astuple
from sys import getsizeof


MIB = 1024 * 1024
_MISSING = object()


class ByteLRU:
    def __init__(self, byte_limit):
        if byte_limit < 0:
            raise ValueError("キャッシュ容量は0以上を指定してください")
        self.byte_limit = byte_limit
        self.entries = OrderedDict()
        self.bytes = self.peak_bytes = self.hits = self.misses = self.evictions = 0

    def fork(self):
        child = copy(self)
        child.entries = self.entries.copy()
        return child

    def clear(self):
        self.entries.clear()
        self.bytes = 0

    def get_or_compute(self, key, compute, estimate):
        entry = self.entries.get(key, _MISSING)
        if entry is not _MISSING:
            self.hits += 1
            self.entries.move_to_end(key)
            return entry[0]
        self.misses += 1
        value = compute()
        if not self.byte_limit:
            return value
        size = estimate(value) + 128  # LRUエントリおよび保持するタプルの概算
        if size <= self.byte_limit:
            while self.bytes + size > self.byte_limit:
                _, (_, old_size) = self.entries.popitem(last=False)
                self.bytes -= old_size
                self.evictions += 1
            self.entries[key] = value, size
            self.bytes += size
            self.peak_bytes = max(self.peak_bytes, self.bytes)
        return value

    def stats(self):
        return dict(entries=len(self.entries), bytes=self.bytes, peak_bytes=self.peak_bytes,
                    byte_limit=self.byte_limit, hits=self.hits, misses=self.misses, evictions=self.evictions)


class CvrpDPCache:
    """道路網・通行止めを構築済みの1問題に結び付ける。"""

    def __init__(self, problem, *, drive_bytes=64 * MIB, route_bytes=4 * MIB):
        self._problem = problem
        self._timing = self._timing_key(problem)
        self.drive = ByteLRU(drive_bytes)
        self.routes = ByteLRU(route_bytes)

    def fork(self):
        """計測分岐間で読み取り専用の値を共有し、LRUの更新は分離する。"""
        child = copy(self)
        child.drive = self.drive.fork()
        child.routes = self.routes.fork()
        return child

    @staticmethod
    def _timing_key(problem):
        fleet = problem.cfg.fleet
        return astuple(problem.cfg.drone), fleet.charge_min, fleet.launch_setup_min

    def ensure_problem(self, problem):
        if problem is not self._problem:
            raise ValueError("キャッシュは作成時のCVRP問題にのみ使用できます")
        timing = self._timing_key(problem)
        if timing != self._timing:
            self.routes.clear()
            self._timing = timing

    def drive_matrix(self, origins, destinations, compute):
        # 有向かつ行・列の順序に依存する。
        key = tuple(origins), tuple(destinations)
        return self.drive.get_or_compute(key, compute, lambda matrix: (
            getsizeof(matrix) + getsizeof(key) + sum(map(getsizeof, key))
        ))

    def fixed_order(self, base, order, compute):
        # センサー候補は構築後に変更しない。候補プールが交換された場合は別キーを使う。
        pools = tuple(self._problem.candidates[sensor] for sensor in order)
        key = (base, order, tuple(id(pool) for pool in pools))

        def cache_entry():
            # 候補プールを保持し、オブジェクトIDの再利用を防ぐ。
            return compute(), pools

        def estimate(entry):
            route, saved_pools = entry
            return (getsizeof(key) + getsizeof(order) + getsizeof(key[2]) + getsizeof(saved_pools)
                    + getsizeof(route) + getsizeof(route.stops) + sum(
                        getsizeof(stop) + getsizeof(stop.__dict__) for stop in route.stops
                    ))

        return self.routes.get_or_compute(key, cache_entry, estimate)[0]

    def stats(self):
        return {"drive": self.drive.stats(), "routes": self.routes.stats()}
