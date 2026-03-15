import numpy as np
import torch
from env.shisen_env import ShisenShoEnv


class Evaluator:
    def __init__(self, network, device, rows=4, cols=4):
        self.network = network
        self.device = device
        self.rows = rows
        self.cols = cols

    def evaluate(self, n_games):
        cleared, no_rearrange, rearranges, steps, rewards = [], [], [], [], []

        self.network.eval()
        with torch.no_grad():
            for _ in range(n_games):
                env = ShisenShoEnv(self.rows, self.cols)
                env.reset()

                while not env.done:
                    valid_actions = env.get_valid_actions()
                    if not valid_actions:
                        break
                    state = env.get_state_tensor()
                    x = state.unsqueeze(0).to(self.device)
                    feat_maps, _ = self.network(x)
                    feat = feat_maps.squeeze(0)
                    logits = self.network.get_action_logits_single(feat, valid_actions)
                    action_idx = logits.argmax().item()
                    action = valid_actions[action_idx]
                    env.step(action)

                c = env.tiles_remaining() == 0
                cleared.append(c)
                no_rearrange.append(c and env.rearrange_count == 0)
                rearranges.append(env.rearrange_count)
                steps.append(env.step_count)
                rewards.append(env.total_reward)

        return {
            'clear_rate': float(np.mean(cleared)),
            'no_rearrange_clear_rate': float(np.mean(no_rearrange)),
            'avg_rearranges': float(np.mean(rearranges)),
            'avg_steps': float(np.mean(steps)),
            'avg_reward': float(np.mean(rewards)),
        }
