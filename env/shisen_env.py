import numpy as np
import torch
from env.path_finder import PathFinder

ROWS = 8
COLS = 17
N_TILE_TYPES = 34
N_TILES = 136
IN_CHANNELS = 38

REWARD_MATCH = 1.0
REWARD_REARRANGE_BLOCKED = -2.0
REWARD_REARRANGE_GREEDY = -10.0
REWARD_CLEAR = 50.0
REWARD_STUCK = -20.0

CURRICULUM_SIZES = [(4, 4), (4, 8), (8, 8), (8, 17)]


class ShisenShoEnv:
    def __init__(self, rows=4, cols=4, max_steps_multiplier=8):
        self.rows = rows
        self.cols = cols
        self.total_pairs = (rows * cols) // 4
        self.max_steps = max_steps_multiplier * self.total_pairs
        self.path_finder = PathFinder(rows, cols)
        self.board = None
        self.tile_positions = None
        self.valid_actions = None
        self.rearrange_count = 0
        self.step_count = 0
        self.total_reward = 0.0
        self.done = False

    def set_board_size(self, rows, cols):
        self.rows = rows
        self.cols = cols
        self.total_pairs = (rows * cols) // 4
        self.max_steps = self.max_steps // (self.rows * self.cols) * (rows * cols)
        self.path_finder = PathFinder(rows, cols)

    def reset(self):
        self.board = self._init_board()
        self.tile_positions = self._get_tile_positions()
        self.rearrange_count = 0
        self.step_count = 0
        self.total_reward = 0.0
        self.done = False
        self.valid_actions = self.path_finder.get_all_valid_pairs(
            self.board, self.tile_positions
        )
        return self.get_state_tensor()

    def _init_board(self):
        n_cells = self.rows * self.cols
        assert n_cells % 4 == 0
        n_types = n_cells // 4
        tile_list = list(range(1, n_types + 1)) * 4
        np.random.shuffle(tile_list)
        return np.array(tile_list, dtype=np.int32).reshape(self.rows, self.cols)

    def _get_tile_positions(self):
        return [(r, c) for r in range(self.rows) for c in range(self.cols)
                if self.board[r][c] != 0]

    def step(self, action):
        if self.done:
            return self.get_state_tensor(), 0.0, True, {}

        self.step_count += 1

        if action == -1:
            return self._handle_rearrange()

        r1, c1, r2, c2 = action
        path = self.path_finder.find_path(self.board, r1, c1, r2, c2)
        if path is None or self.board[r1][c1] != self.board[r2][c2]:
            reward = -1.0
            self.total_reward += reward
            return self.get_state_tensor(), reward, False, {"invalid": True}

        self.board[r1][c1] = 0
        self.board[r2][c2] = 0
        self.tile_positions = self._get_tile_positions()
        self.valid_actions = self.path_finder.get_all_valid_pairs(
            self.board, self.tile_positions
        )

        reward = REWARD_MATCH

        if len(self.tile_positions) == 0:
            reward += REWARD_CLEAR
            self.done = True
            self.total_reward += reward
            return self.get_state_tensor(), reward, True, {"cleared": True}

        if self.step_count >= self.max_steps:
            reward += REWARD_STUCK
            self.done = True
            self.total_reward += reward
            return self.get_state_tensor(), reward, True, {"timeout": True}

        self.total_reward += reward
        return self.get_state_tensor(), reward, False, {}

    def _handle_rearrange(self):
        has_valid = len(self.valid_actions) > 0
        reward = REWARD_REARRANGE_GREEDY if has_valid else REWARD_REARRANGE_BLOCKED

        self.rearrange_count += 1
        remaining = [(r, c) for r in range(self.rows)
                     for c in range(self.cols) if self.board[r][c] != 0]
        values = [self.board[r][c] for (r, c) in remaining]
        np.random.shuffle(values)
        new_board = np.zeros((self.rows, self.cols), dtype=np.int32)
        for (r, c), v in zip(remaining, values):
            new_board[r][c] = v
        self.board = new_board
        self.tile_positions = self._get_tile_positions()
        self.valid_actions = self.path_finder.get_all_valid_pairs(
            self.board, self.tile_positions
        )

        if len(self.valid_actions) == 0 and len(self.tile_positions) > 0:
            reward += REWARD_STUCK
            self.done = True
            self.total_reward += reward
            return self.get_state_tensor(), reward, True, {"stuck_after_rearrange": True}

        if self.step_count >= self.max_steps:
            reward += REWARD_STUCK
            self.done = True
            self.total_reward += reward
            return self.get_state_tensor(), reward, True, {"timeout": True}

        self.total_reward += reward
        return self.get_state_tensor(), reward, False, {"rearranged": True}

    def get_state_tensor(self):
        n_ch = IN_CHANNELS
        state = np.zeros((n_ch, self.rows, self.cols), dtype=np.float32)

        for r in range(self.rows):
            for c in range(self.cols):
                t = self.board[r][c]
                if t == 0:
                    state[0, r, c] = 1.0
                else:
                    state[t, r, c] = 1.0

        horiz, vert = self.path_finder.compute_corridor_maps(self.board)
        state[N_TILE_TYPES + 1, :self.rows, :self.cols] = horiz
        state[N_TILE_TYPES + 2, :self.rows, :self.cols] = vert

        rearrange_density = min(self.rearrange_count / max(self.total_pairs, 1), 1.0)
        state[N_TILE_TYPES + 3, :self.rows, :self.cols] = rearrange_density

        full = np.zeros((n_ch, ROWS, COLS), dtype=np.float32)
        full[:, :self.rows, :self.cols] = state
        return torch.tensor(full, dtype=torch.float32)

    def get_valid_actions(self):
        actions = list(self.valid_actions)
        actions.append(-1)
        return actions

    def get_valid_match_actions(self):
        return list(self.valid_actions)

    def is_blocked(self):
        return len(self.valid_actions) == 0

    def tiles_remaining(self):
        return len(self.tile_positions)

    def clone(self):
        env = ShisenShoEnv(self.rows, self.cols)
        env.total_pairs = self.total_pairs
        env.max_steps = self.max_steps
        env.board = self.board.copy()
        env.tile_positions = list(self.tile_positions)
        env.valid_actions = list(self.valid_actions)
        env.rearrange_count = self.rearrange_count
        env.step_count = self.step_count
        env.total_reward = self.total_reward
        env.done = self.done
        return env
