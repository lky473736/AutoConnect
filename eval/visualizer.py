import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from PIL import Image
import io
import torch
import torch.nn.functional as F

from env.shisen_env import ShisenShoEnv
from env.path_finder import PathFinder

PALETTE = [
    '#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231',
    '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#fabed4',
    '#469990', '#dcbeff', '#9a6324', '#fffac8', '#800000',
    '#aaffc3', '#808000', '#ffd8b1', '#000075', '#a9a9a9',
    '#f0e442', '#e6beff', '#aa6e28', '#fffacd', '#d2691e',
    '#7fffd4', '#00ced1', '#ff6347', '#6a5acd', '#228b22',
    '#ff1493', '#00bfff', '#ff8c00', '#8b0000',
]
LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'


def _tile_label(tid):
    return LETTERS[(tid - 1) % len(LETTERS)] if tid != 0 else ''


def _tile_color(tid):
    return PALETTE[(tid - 1) % len(PALETTE)] if tid != 0 else '#2a2a2a'


def _text_color(hex_color):
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return '#111111' if lum > 128 else '#eeeeee'


def _render_frame(board, rows, cols, path_cells=None,
                  step=0, reward=0.0, total_reward=0.0,
                  rearranges=0,
                  matched=0, total_pairs=0,
                  cleared=False, is_rearrange=False, value=0.0):
    path_set = set(path_cells) if path_cells else set()

    CELL = 38
    PAD = 6
    HEADER = 32
    FOOTER = 36

    fig_w = max(cols * CELL + PAD * 2, 300)
    fig_h = rows * CELL + PAD * 2 + HEADER + FOOTER

    fig = plt.figure(figsize=(fig_w / 90, fig_h / 90), dpi=90)
    fig.patch.set_facecolor('#181818')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.set_aspect('equal')
    ax.axis('off')

    board_y0 = FOOTER + PAD
    board_y1 = board_y0 + rows * CELL

    ax.add_patch(patches.Rectangle(
        (PAD - 2, board_y0 - 2), cols * CELL + 4, rows * CELL + 4,
        linewidth=0, facecolor='#333333'
    ))

    for r in range(rows):
        for c in range(cols):
            tid = board[r][c]
            x = PAD + c * CELL
            y = board_y0 + (rows - 1 - r) * CELL
            color = _tile_color(tid)
            in_path = (r, c) in path_set and tid != 0
            border_c = '#ffdd00' if in_path else ('#555555' if tid == 0 else '#888888')
            border_w = 2.5 if in_path else 0.5

            ax.add_patch(patches.FancyBboxPatch(
                (x + 1, y + 1), CELL - 2, CELL - 2,
                boxstyle='round,pad=1',
                linewidth=border_w,
                edgecolor=border_c,
                facecolor=color
            ))

            if tid != 0:
                fc = _text_color(color)
                ax.text(x + CELL / 2, y + CELL / 2, _tile_label(tid),
                        ha='center', va='center',
                        fontsize=CELL // 3.5, color=fc,
                        fontweight='bold', fontfamily='monospace')

    if len(path_set) >= 2 and path_cells:
        xs = [PAD + c * CELL + CELL / 2 for (r, c) in path_cells]
        ys = [board_y0 + (rows - 1 - r) * CELL + CELL / 2 for (r, c) in path_cells]
        ax.plot(xs, ys, color='#ffdd00', linewidth=2.0, alpha=0.85, zorder=6,
                solid_capstyle='round', solid_joinstyle='round')

    if cleared:
        ax.add_patch(patches.Rectangle(
            (0, board_y0), fig_w, rows * CELL,
            facecolor='#00aa44', alpha=0.3
        ))
        ax.text(fig_w / 2, board_y0 + rows * CELL / 2, 'CLEARED!',
                ha='center', va='center',
                fontsize=28, color='#ffffff', fontweight='bold',
                fontfamily='monospace',
                bbox=dict(facecolor='#00aa44', alpha=0.7, pad=6))

    elif is_rearrange:
        ax.text(fig_w / 2, board_y0 + rows * CELL / 2, 'REARRANGE',
                ha='center', va='center',
                fontsize=18, color='#ff8800', fontweight='bold',
                fontfamily='monospace', alpha=0.6)

    if total_pairs > 0:
        bar_x = PAD
        bar_w = cols * CELL
        bar_h = 8
        bar_y = FOOTER - bar_h - 4
        progress = matched / total_pairs
        ax.add_patch(patches.Rectangle(
            (bar_x, bar_y), bar_w, bar_h,
            facecolor='#333333', linewidth=0
        ))
        ax.add_patch(patches.Rectangle(
            (bar_x, bar_y), bar_w * progress, bar_h,
            facecolor='#00cc66', linewidth=0
        ))
        ax.text(bar_x + bar_w / 2, bar_y + bar_h / 2,
                f'{matched}/{total_pairs} pairs',
                ha='center', va='center', fontsize=6.5,
                color='#ffffff', fontfamily='monospace')

    dot_y = 14
    rarr_color = '#ff6600' if rearranges > 0 else '#44bb44'
    rarr_text = f'rearranges: {rearranges}'
    ax.text(PAD, dot_y, rarr_text,
            ha='left', va='center',
            fontsize=7, color=rarr_color, fontfamily='monospace', fontweight='bold')

    step_text = f'step {step}   reward {reward:+.1f}   total {total_reward:.1f}   V={value:.2f}'
    ax.text(fig_w / 2, dot_y, step_text,
            ha='center', va='center',
            fontsize=7, color='#cccccc', fontfamily='monospace')

    board_label = f'{rows}x{cols}'
    ax.text(fig_w - PAD, dot_y, board_label,
            ha='right', va='center',
            fontsize=7, color='#666666', fontfamily='monospace')

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0,
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


class Visualizer:
    def __init__(self, rows=4, cols=4):
        self.rows = rows
        self.cols = cols

    def save_gif(self, network, device, filepath='figures/eval.gif', duration_ms=450):
        env = ShisenShoEnv(self.rows, self.cols)
        pf = PathFinder(self.rows, self.cols)
        env.reset()

        total_pairs = env.total_pairs
        matched = 0

        network.eval()

        frames = [_render_frame(
            env.board, self.rows, self.cols,
            step=0, reward=0.0, total_reward=0.0,
            rearranges=0,
            matched=0, total_pairs=total_pairs,
            value=0.0
        )]

        with torch.no_grad():
            while not env.done:
                valid_actions = env.get_valid_actions()
                if not valid_actions:
                    break

                state = env.get_state_tensor()
                x = state.unsqueeze(0).to(device)
                feat_maps, values = network(x)
                feat = feat_maps.squeeze(0)
                value = values.item()
                logits = network.get_action_logits_single(feat, valid_actions)
                action_idx = logits.argmax().item()
                action = valid_actions[action_idx]

                is_rearrange = (action == -1)
                path_cells = []
                if not is_rearrange:
                    r1, c1, r2, c2 = action
                    path_cells = pf.find_path(env.board, r1, c1, r2, c2) or []
                    matched += 1

                _, reward, done, _ = env.step(action)

                frames.append(_render_frame(
                    env.board, self.rows, self.cols,
                    path_cells=path_cells,
                    step=env.step_count,
                    reward=reward,
                    total_reward=env.total_reward,
                    rearranges=env.rearrange_count,
                    matched=matched,
                    total_pairs=total_pairs,
                    cleared=(env.tiles_remaining() == 0),
                    is_rearrange=is_rearrange,
                    value=value,
                ))

        if frames:
            durations = [duration_ms] * len(frames)
            if len(frames) > 1:
                durations[-1] = 2500
            frames[0].save(
                filepath,
                save_all=True,
                append_images=frames[1:],
                optimize=False,
                duration=durations,
                loop=0
            )
