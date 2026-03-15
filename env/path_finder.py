import numpy as np


class PathFinder:
    def __init__(self, rows, cols):
        self.rows = rows
        self.cols = cols

    def find_path(self, board, r1, c1, r2, c2):
        if r1 == r2 and c1 == c2:
            return None

        path = self._one_segment(board, r1, c1, r2, c2)
        if path:
            return path

        path = self._two_segments(board, r1, c1, r2, c2)
        if path:
            return path

        path = self._three_segments(board, r1, c1, r2, c2)
        if path:
            return path

        return None

    def _is_clear_horizontal(self, board, r, c1, c2):
        if c1 > c2:
            c1, c2 = c2, c1
        for c in range(c1, c2 + 1):
            if 0 <= r < self.rows and 0 <= c < self.cols:
                if board[r][c] != 0:
                    return False
        return True

    def _is_clear_vertical(self, board, c, r1, r2):
        if r1 > r2:
            r1, r2 = r2, r1
        for r in range(r1, r2 + 1):
            if 0 <= r < self.rows and 0 <= c < self.cols:
                if board[r][c] != 0:
                    return False
        return True

    def _is_clear_horizontal_excl(self, board, r, c1, c2, er, ec):
        if c1 > c2:
            c1, c2 = c2, c1
        for c in range(c1, c2 + 1):
            if 0 <= r < self.rows and 0 <= c < self.cols:
                if (r == er and c == ec):
                    continue
                if board[r][c] != 0:
                    return False
        return True

    def _is_clear_vertical_excl(self, board, c, r1, r2, er, ec):
        if r1 > r2:
            r1, r2 = r2, r1
        for r in range(r1, r2 + 1):
            if 0 <= r < self.rows and 0 <= c < self.cols:
                if (r == er and c == ec):
                    continue
                if board[r][c] != 0:
                    return False
        return True

    def _one_segment(self, board, r1, c1, r2, c2):
        if r1 == r2:
            cl, cr = (c1, c2) if c1 < c2 else (c2, c1)
            for c in range(cl + 1, cr):
                if board[r1][c] != 0:
                    return None
            return [(r1, c1), (r2, c2)]
        if c1 == c2:
            ru, rd = (r1, r2) if r1 < r2 else (r2, r1)
            for r in range(ru + 1, rd):
                if board[r][c1] != 0:
                    return None
            return [(r1, c1), (r2, c2)]
        return None

    def _two_segments(self, board, r1, c1, r2, c2):
        corner1 = (r1, c2)
        if (0 <= corner1[0] < self.rows and 0 <= corner1[1] < self.cols
                and board[corner1[0]][corner1[1]] == 0):
            seg1 = self._one_segment(board, r1, c1, r1, c2)
            seg2 = self._one_segment(board, r1, c2, r2, c2)
            if seg1 and seg2:
                return [(r1, c1), corner1, (r2, c2)]

        corner2 = (r2, c1)
        if (0 <= corner2[0] < self.rows and 0 <= corner2[1] < self.cols
                and board[corner2[0]][corner2[1]] == 0):
            seg1 = self._one_segment(board, r1, c1, r2, c1)
            seg2 = self._one_segment(board, r2, c1, r2, c2)
            if seg1 and seg2:
                return [(r1, c1), corner2, (r2, c2)]

        return None

    def _three_segments(self, board, r1, c1, r2, c2):
        for rm in range(-1, self.rows + 1):
            if rm == r1 or rm == r2:
                continue
            ok1 = self._vert_clear_extended(board, c1, r1, rm, r1, c1)
            ok2 = self._horiz_clear_extended(board, rm, c1, c2, r1, c1, r2, c2)
            ok3 = self._vert_clear_extended(board, c2, rm, r2, r2, c2)
            if ok1 and ok2 and ok3:
                return [(r1, c1), (rm, c1), (rm, c2), (r2, c2)]

        for cm in range(-1, self.cols + 1):
            if cm == c1 or cm == c2:
                continue
            ok1 = self._horiz_clear_extended(board, r1, c1, cm, r1, c1)
            ok2 = self._vert_clear_extended(board, cm, r1, r2, r1, c1, r2, c2)
            ok3 = self._horiz_clear_extended(board, r2, cm, c2, r2, c2)
            if ok1 and ok2 and ok3:
                return [(r1, c1), (r1, cm), (r2, cm), (r2, c2)]

        return None

    def _vert_clear_extended(self, board, c, r_from, r_to, *excl):
        excl_set = set(zip(excl[::2], excl[1::2])) if excl else set()
        r_lo, r_hi = (r_from, r_to) if r_from <= r_to else (r_to, r_from)
        for r in range(r_lo, r_hi + 1):
            if (r, c) in excl_set:
                continue
            if 0 <= r < self.rows and 0 <= c < self.cols:
                if board[r][c] != 0:
                    return False
        return True

    def _horiz_clear_extended(self, board, r, c_from, c_to, *excl):
        excl_set = set(zip(excl[::2], excl[1::2])) if excl else set()
        c_lo, c_hi = (c_from, c_to) if c_from <= c_to else (c_to, c_from)
        for c in range(c_lo, c_hi + 1):
            if (r, c) in excl_set:
                continue
            if 0 <= r < self.rows and 0 <= c < self.cols:
                if board[r][c] != 0:
                    return False
        return True

    def get_all_valid_pairs(self, board, tile_positions):
        valid = []
        by_type = {}
        for (r, c) in tile_positions:
            t = board[r][c]
            if t == 0:
                continue
            by_type.setdefault(t, []).append((r, c))

        for t, positions in by_type.items():
            n = len(positions)
            for i in range(n):
                for j in range(i + 1, n):
                    r1, c1 = positions[i]
                    r2, c2 = positions[j]
                    if self.find_path(board, r1, c1, r2, c2):
                        valid.append((r1, c1, r2, c2))
        return valid

    def compute_connectivity(self, board, tile_positions):
        by_type = {}
        for (r, c) in tile_positions:
            t = board[r][c]
            if t == 0:
                continue
            by_type.setdefault(t, []).append((r, c))

        conn_map = np.zeros((self.rows, self.cols), dtype=np.float32)
        for t, positions in by_type.items():
            n = len(positions)
            for i in range(n):
                for j in range(i + 1, n):
                    r1, c1 = positions[i]
                    r2, c2 = positions[j]
                    if self.find_path(board, r1, c1, r2, c2):
                        conn_map[r1][c1] += 1
                        conn_map[r2][c2] += 1
        return conn_map

    def compute_isolation_risk(self, board, tile_positions):
        by_type = {}
        for (r, c) in tile_positions:
            t = board[r][c]
            if t == 0:
                continue
            by_type.setdefault(t, []).append((r, c))

        risk_map = np.zeros((self.rows, self.cols), dtype=np.float32)
        for t, positions in by_type.items():
            n = len(positions)
            if n <= 1:
                for (r, c) in positions:
                    risk_map[r][c] = 1.0
                continue
            for i in range(n):
                r1, c1 = positions[i]
                isolated = 0
                for j in range(n):
                    if i == j:
                        continue
                    r2, c2 = positions[j]
                    if not self.find_path(board, r1, c1, r2, c2):
                        isolated += 1
                risk_map[r1][c1] = isolated / (n - 1)
        return risk_map

    def compute_corridor_maps(self, board):
        horiz = np.zeros((self.rows, self.cols), dtype=np.float32)
        for r in range(self.rows):
            count = 0
            for c in range(self.cols):
                if board[r][c] == 0:
                    count += 1
                else:
                    count = 0
                horiz[r][c] = count

        vert = np.zeros((self.rows, self.cols), dtype=np.float32)
        for c in range(self.cols):
            count = 0
            for r in range(self.rows):
                if board[r][c] == 0:
                    count += 1
                else:
                    count = 0
                vert[r][c] = count

        max_h = horiz.max() if horiz.max() > 0 else 1
        max_v = vert.max() if vert.max() > 0 else 1
        return horiz / max_h, vert / max_v
