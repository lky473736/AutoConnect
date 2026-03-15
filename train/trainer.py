import os
import csv
import time
import random
from datetime import datetime
import numpy as np
import torch
import torch.optim as optim

from model.network import ShisenNet
from model.ppo import PPOLoss
from train.self_play import EpisodeCollector
from eval.evaluator import Evaluator
from eval.visualizer import Visualizer
from env.shisen_env import CURRICULUM_SIZES


class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device(
            config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        )

        self.network = ShisenNet(
            num_res_blocks=config.get('num_res_blocks', 6),
            channels=config.get('channels', 64)
        ).to(self.device)

        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=config.get('lr', 3e-4),
            weight_decay=config.get('weight_decay', 1e-4)
        )
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, step_size=200, gamma=0.5
        )

        self.ppo_loss = PPOLoss(
            clip_eps=config.get('clip_eps', 0.2),
            entropy_coef=config.get('entropy_coef', 0.02),
            value_coef=config.get('value_coef', 0.5)
        )

        self.batch_size = config.get('batch_size', 64)
        self.n_epochs = config.get('n_epochs', 4)
        self.n_self_play_games = config.get('n_self_play_games', 20)
        self.n_eval_games = config.get('n_eval_games', 20)
        self.gamma = config.get('gamma', 0.99)
        self.gae_lambda = config.get('gae_lambda', 0.95)
        self.temperature = config.get('temperature', 1.0)

        self.rows, self.cols = CURRICULUM_SIZES[0]
        self.curriculum_idx = 0
        self.curriculum_threshold = config.get('curriculum_threshold', 0.7)
        self.curriculum_nr_threshold = config.get('curriculum_nr_threshold', 0.3)
        self.curriculum_patience = config.get('curriculum_patience', 10)
        self.curriculum_success_count = 0

        self.best_nr_rate = 0.0
        self.eval_gif_interval = config.get('eval_gif_interval', 20)

        os.makedirs('logs', exist_ok=True)
        os.makedirs('figures', exist_ok=True)
        os.makedirs('checkpoints', exist_ok=True)

        self.log_path = os.path.join('logs', 'train_log.csv')
        self._init_log()

    def _init_log(self):
        with open(self.log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'iteration', 'board_size', 'time_elapsed',
                'sp_clear_rate', 'sp_no_rearrange_rate',
                'sp_avg_rearranges', 'sp_avg_steps', 'sp_avg_reward',
                'n_samples',
                'policy_loss', 'value_loss', 'entropy',
                'eval_clear_rate', 'eval_no_rearrange_rate',
                'eval_avg_rearranges', 'eval_avg_steps', 'eval_avg_reward',
                'lr'
            ])

    def _log(self, row):
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        line = f'[{ts}] ' + ' | '.join(str(x) for x in row)
        print(line, flush=True)
        with open(self.log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([ts] + row)

    def _print_header(self):
        cols = [
            'timestamp', 'iter', 'board', 'time',
            'sp_clr', 'sp_nr', 'sp_rarr', 'sp_stp', 'sp_rwd',
            'N',
            'p_loss', 'v_loss', 'entropy',
            'ev_clr', 'ev_nr', 'ev_rarr', 'ev_stp', 'ev_rwd',
            'lr'
        ]
        print(' | '.join(f'{c:>19}' if c == 'timestamp' else f'{c:>9}' for c in cols), flush=True)
        print('-' * (12 * len(cols) + 12), flush=True)

    def train(self, n_iterations=1000):
        start_time = time.time()
        self._print_header()

        for iteration in range(1, n_iterations + 1):
            collector = EpisodeCollector(
                self.network, self.device,
                self.rows, self.cols,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                temperature=self.temperature
            )
            samples, sp_stats = collector.run(self.n_self_play_games)

            sp_clear = float(np.mean([s['cleared'] for s in sp_stats]))
            sp_nr = float(np.mean([s['no_rearrange'] for s in sp_stats]))
            sp_rarr = float(np.mean([s['rearranges'] for s in sp_stats]))
            sp_steps = float(np.mean([s['steps'] for s in sp_stats]))
            sp_reward = float(np.mean([s['total_reward'] for s in sp_stats]))

            p_losses, v_losses, entropies = [], [], []
            if len(samples) >= self.batch_size:
                random.shuffle(samples)
                for _ in range(self.n_epochs):
                    for i in range(0, len(samples), self.batch_size):
                        batch = samples[i:i + self.batch_size]
                        if len(batch) < 8:
                            continue
                        total_loss, p_loss, v_loss, ent = self.ppo_loss.compute(
                            self.network, batch, self.device
                        )
                        self.optimizer.zero_grad()
                        total_loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                        self.optimizer.step()
                        p_losses.append(p_loss)
                        v_losses.append(v_loss)
                        entropies.append(ent)

            self.scheduler.step()

            p_loss_avg = float(np.mean(p_losses)) if p_losses else 0.0
            v_loss_avg = float(np.mean(v_losses)) if v_losses else 0.0
            ent_avg = float(np.mean(entropies)) if entropies else 0.0

            evaluator = Evaluator(
                self.network, self.device,
                self.rows, self.cols
            )
            eval_stats = evaluator.evaluate(self.n_eval_games)

            elapsed = time.time() - start_time
            lr = self.optimizer.param_groups[0]['lr']
            board_size = f'{self.rows}x{self.cols}'

            row = [
                iteration, board_size, f'{elapsed:.1f}s',
                f'{sp_clear:.3f}', f'{sp_nr:.3f}',
                f'{sp_rarr:.2f}', f'{sp_steps:.1f}', f'{sp_reward:.2f}',
                len(samples),
                f'{p_loss_avg:.4f}', f'{v_loss_avg:.4f}', f'{ent_avg:.4f}',
                f'{eval_stats["clear_rate"]:.3f}',
                f'{eval_stats["no_rearrange_clear_rate"]:.3f}',
                f'{eval_stats["avg_rearranges"]:.2f}',
                f'{eval_stats["avg_steps"]:.1f}',
                f'{eval_stats["avg_reward"]:.2f}',
                f'{lr:.6f}'
            ]
            self._log(row)

            if eval_stats['no_rearrange_clear_rate'] > self.best_nr_rate:
                self.best_nr_rate = eval_stats['no_rearrange_clear_rate']
                torch.save({
                    'iteration': iteration,
                    'model_state': self.network.state_dict(),
                    'optimizer_state': self.optimizer.state_dict(),
                    'rows': self.rows,
                    'cols': self.cols,
                    'eval_stats': eval_stats,
                }, 'checkpoints/best_model.pt')

            if iteration % 50 == 0:
                ckpt = f'checkpoints/iter_{iteration:04d}_{board_size}.pt'
                torch.save({
                    'iteration': iteration,
                    'model_state': self.network.state_dict(),
                    'optimizer_state': self.optimizer.state_dict(),
                    'rows': self.rows,
                    'cols': self.cols,
                }, ckpt)

            if iteration % self.eval_gif_interval == 0:
                viz = Visualizer(self.rows, self.cols)
                gif_path = f'figures/iter_{iteration:04d}_{board_size}.gif'
                viz.save_gif(
                    self.network, self.device,
                    filepath=gif_path
                )
                print(f'  [GIF saved] {gif_path}', flush=True)

            cleared_ok = eval_stats['clear_rate'] >= self.curriculum_threshold
            nr_ok = eval_stats['no_rearrange_clear_rate'] >= self.curriculum_nr_threshold

            if cleared_ok and nr_ok:
                self.curriculum_success_count += 1
                if self.curriculum_success_count >= self.curriculum_patience:
                    self.curriculum_success_count = 0
                    self._try_advance_curriculum()
            else:
                self.curriculum_success_count = 0

    def _try_advance_curriculum(self):
        next_idx = self.curriculum_idx + 1
        if next_idx < len(CURRICULUM_SIZES):
            self.curriculum_idx = next_idx
            self.rows, self.cols = CURRICULUM_SIZES[next_idx]
            self.best_nr_rate = 0.0
            print(f'\n[Curriculum] Advanced to {self.rows}x{self.cols}\n', flush=True)
        else:
            print(f'\n[Curriculum] Already at max board size {self.rows}x{self.cols}\n', flush=True)
