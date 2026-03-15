import math
import numpy as np
import torch


class MCTSNode:
    def __init__(self, prior, parent=None, action=None):
        self.prior = prior
        self.parent = parent
        self.action = action
        self.children = {}
        self.N = 0
        self.W = 0.0
        self.Q = 0.0

    def is_leaf(self):
        return len(self.children) == 0

    def update(self, value):
        self.N += 1
        self.W += value
        self.Q = self.W / self.N

    def ucb_score(self, c_puct):
        if self.parent is None:
            return 0.0
        return self.Q + c_puct * self.prior * math.sqrt(self.parent.N) / (1 + self.N)


class MCTS:
    def __init__(self, network, device, n_simulations=800, c_puct=1.5):
        self.network = network
        self.device = device
        self.n_simulations = n_simulations
        self.c_puct = c_puct

    def search(self, env):
        root = MCTSNode(prior=1.0)
        state_tensor = env.get_state_tensor()
        valid_actions = env.get_valid_actions()

        policy, value = self.network.predict(state_tensor, valid_actions, self.device)
        self._expand(root, valid_actions, policy)

        for _ in range(self.n_simulations):
            env_copy = env.clone()
            node = root
            path = [node]

            while not node.is_leaf():
                action_key, node = self._select(node)
                step_action = -1 if action_key == 'rearrange' else action_key
                _, _, done, _ = env_copy.step(step_action)
                path.append(node)
                if done:
                    break

            if not env_copy.done:
                st = env_copy.get_state_tensor()
                va = env_copy.get_valid_actions()
                p, v = self.network.predict(st, va, self.device)
                if len(va) > 0:
                    self._expand(node, va, p)
                leaf_value = v
            else:
                tiles_left = env_copy.tiles_remaining()
                leaf_value = 1.0 if tiles_left == 0 else 0.0

            self._backprop(path, leaf_value)

        return self._get_policy(root, env), root

    def _select(self, node):
        best_score = -float('inf')
        best_action = None
        best_child = None
        for action_key, child in node.children.items():
            score = child.ucb_score(self.c_puct)
            if score > best_score:
                best_score = score
                best_action = action_key
                best_child = child
        return best_action, best_child

    def _expand(self, node, valid_actions, policy):
        flat_size = policy.shape[0]
        for action in valid_actions:
            key = self._action_to_key(action)
            idx = self.network.action_to_index(action, flat_size)
            prior = policy[idx].item()
            node.children[key] = MCTSNode(prior=prior, parent=node, action=action)

    def _backprop(self, path, value):
        for node in reversed(path):
            node.update(value)

    def _get_policy(self, root, env):
        valid_actions = env.get_valid_actions()
        counts = {}
        total = 0
        for action in valid_actions:
            key = self._action_to_key(action)
            if key in root.children:
                n = root.children[key].N
                counts[key] = n
                total += n

        policy = {}
        for action in valid_actions:
            key = self._action_to_key(action)
            policy[key] = counts.get(key, 0) / (total + 1e-8)

        return policy

    def select_action(self, policy, valid_actions, temperature=1.0):
        keys = [self._action_to_key(a) for a in valid_actions]
        probs = np.array([policy.get(k, 0.0) for k in keys], dtype=np.float64)
        probs_sum = probs.sum()
        if probs_sum < 1e-8:
            probs = np.ones(len(valid_actions)) / len(valid_actions)
        else:
            probs = probs / probs_sum

        if temperature == 0:
            idx = np.argmax(probs)
        else:
            probs_t = np.power(probs, 1.0 / temperature)
            probs_t /= probs_t.sum()
            idx = np.random.choice(len(valid_actions), p=probs_t)

        return valid_actions[idx]

    def _action_to_key(self, action):
        if action == -1:
            return 'rearrange'
        return tuple(action)
