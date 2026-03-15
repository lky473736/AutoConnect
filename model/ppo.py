import torch
import torch.nn.functional as F


def compute_gae(rewards, values, dones, gamma=0.99, gae_lambda=0.95):
    n = len(rewards)
    advantages = torch.zeros(n)
    gae = 0.0
    for t in reversed(range(n)):
        mask = 1.0 - dones[t].item()
        next_val = values[t + 1].item() if t < n - 1 else 0.0
        delta = rewards[t].item() + gamma * next_val * mask - values[t].item()
        gae = delta + gamma * gae_lambda * mask * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def normalize_advantages(samples):
    advs = torch.tensor([s['advantage'] for s in samples])
    mean = advs.mean()
    std = advs.std() + 1e-8
    for s in samples:
        s['advantage'] = (s['advantage'] - mean.item()) / std.item()
    return samples


class PPOLoss:
    def __init__(self, clip_eps=0.2, entropy_coef=0.02, value_coef=0.5):
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef

    def compute(self, network, batch, device):
        states = torch.stack([s['state'] for s in batch]).to(device)
        network.train()
        feat_maps, new_values = network(states)

        policy_losses, entropies = [], []
        for i, sample in enumerate(batch):
            feat = feat_maps[i]
            logits = network.get_action_logits_single(feat, sample['valid_actions'])
            log_probs = F.log_softmax(logits, dim=0)
            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum()

            new_log_prob = log_probs[sample['action_idx']]
            old_log_prob = torch.tensor(sample['old_log_prob'], dtype=torch.float32, device=device)
            ratio = (new_log_prob - old_log_prob).exp()
            adv = torch.tensor(sample['advantage'], dtype=torch.float32, device=device)

            l1 = ratio * adv
            l2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv
            policy_losses.append(-torch.min(l1, l2))
            entropies.append(entropy)

        returns = torch.tensor(
            [s['return'] for s in batch], dtype=torch.float32, device=device
        )
        policy_loss = torch.stack(policy_losses).mean()
        entropy = torch.stack(entropies).mean()
        value_loss = F.mse_loss(new_values, returns)

        total = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
        return total, policy_loss.item(), value_loss.item(), entropy.item()
