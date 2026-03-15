import torch
import torch.nn as nn
import torch.nn.functional as F

IN_CHANNELS = 38
BOARD_ROWS = 8
BOARD_COLS = 17


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        r = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + r)


class ShisenNet(nn.Module):
    def __init__(self, num_res_blocks=6, channels=64):
        super().__init__()
        self.channels = channels
        self.input_conv = nn.Sequential(
            nn.Conv2d(IN_CHANNELS, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU()
        )
        self.res_blocks = nn.Sequential(
            *[ResBlock(channels) for _ in range(num_res_blocks)]
        )
        self.pair_scorer = nn.Sequential(
            nn.Linear(2 * channels, channels),
            nn.ReLU(),
            nn.Linear(channels, 1)
        )
        self.rearrange_scorer = nn.Linear(channels, 1)
        self.value_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        h = self.input_conv(x)
        h = self.res_blocks(h)
        v = self.value_head(h).squeeze(-1)
        return h, v

    def get_action_logits_single(self, feat_map, valid_actions):
        logits = []
        for action in valid_actions:
            if action == -1:
                g = feat_map.mean(dim=[1, 2])
                s = self.rearrange_scorer(g)
            else:
                r1, c1, r2, c2 = action
                f1 = feat_map[:, r1, c1]
                f2 = feat_map[:, r2, c2]
                s = self.pair_scorer(torch.cat([f1, f2]))
            logits.append(s.squeeze(-1))
        return torch.stack(logits)

    def predict(self, state_tensor, valid_actions, device):
        self.eval()
        with torch.no_grad():
            x = state_tensor.unsqueeze(0).to(device)
            feat_maps, values = self.forward(x)
            feat_map = feat_maps.squeeze(0)
            v = values.item()

        if len(valid_actions) == 0:
            return torch.zeros(0, device=device), v

        logits = self.get_action_logits_single(feat_map, valid_actions)
        probs = F.softmax(logits, dim=0)
        return probs, v
