import torch
import torch.nn.functional as F
from env.shisen_env import ShisenShoEnv
from model.ppo import compute_gae, normalize_advantages


class EpisodeCollector:
    def __init__(self, network, device, rows, cols,
                 gamma=0.99, gae_lambda=0.95, temperature=1.0):
        self.network = network
        self.device = device
        self.rows = rows
        self.cols = cols
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.temperature = temperature

    def run(self, n_games):
        all_samples = []
        stats_list = []
        for _ in range(n_games):
            samples, stats = self._collect_game()
            all_samples.extend(samples)
            stats_list.append(stats)
        all_samples = normalize_advantages(all_samples)
        return all_samples, stats_list

    def _collect_game(self):
        env = ShisenShoEnv(self.rows, self.cols)
        env.reset()

        trajectory = []
        self.network.eval()

        with torch.no_grad():
            while not env.done:
                valid_actions = env.get_valid_actions()
                if not valid_actions:
                    break

                state = env.get_state_tensor()
                x = state.unsqueeze(0).to(self.device)
                feat_maps, values = self.network(x)
                feat = feat_maps.squeeze(0)
                value = values.item()

                logits = self.network.get_action_logits_single(feat, valid_actions)
                probs = F.softmax(logits / max(self.temperature, 1e-6), dim=0)
                action_idx = torch.multinomial(probs, 1).item()
                old_log_prob = F.log_softmax(logits, dim=0)[action_idx].item()

                action = valid_actions[action_idx]
                _, reward, done, _ = env.step(action)

                trajectory.append({
                    'state': state,
                    'valid_actions': valid_actions,
                    'action_idx': action_idx,
                    'old_log_prob': old_log_prob,
                    'value': value,
                    'reward': float(reward),
                    'done': float(done),
                })

        if not trajectory:
            cleared = env.tiles_remaining() == 0
            return [], {
                'cleared': cleared,
                'no_rearrange': cleared and env.rearrange_count == 0,
                'rearranges': env.rearrange_count,
                'steps': env.step_count,
                'total_reward': env.total_reward,
            }

        rewards = torch.tensor([t['reward'] for t in trajectory])
        values_t = torch.tensor([t['value'] for t in trajectory])
        dones_t = torch.tensor([t['done'] for t in trajectory])

        advantages, returns = compute_gae(rewards, values_t, dones_t, self.gamma, self.gae_lambda)

        samples = []
        for i, t in enumerate(trajectory):
            samples.append({
                'state': t['state'],
                'valid_actions': t['valid_actions'],
                'action_idx': t['action_idx'],
                'old_log_prob': t['old_log_prob'],
                'advantage': advantages[i].item(),
                'return': returns[i].item(),
            })

        cleared = env.tiles_remaining() == 0
        return samples, {
            'cleared': cleared,
            'no_rearrange': cleared and env.rearrange_count == 0,
            'rearranges': env.rearrange_count,
            'steps': env.step_count,
            'total_reward': env.total_reward,
        }
