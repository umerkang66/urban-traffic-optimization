"""
Deep Q-Network Agent for Route Optimization
============================================
DQN implementation using PyTorch for learning optimal route selection.
Supports experience replay, target network, and epsilon-greedy exploration.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import deque
import random
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json


class DQNetwork(nn.Module):
    """
    Deep Q-Network architecture for route selection.

    Input: State vector (route features + temporal features)
    Output: Q-values for each candidate route
    """

    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden_sizes: List[int] = [256, 128, 64],
    ):
        super(DQNetwork, self).__init__()

        self.state_size = state_size
        self.action_size = action_size

        # Build network layers
        layers = []
        prev_size = state_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.Dropout(0.2))
            prev_size = hidden_size

        self.feature_layers = nn.Sequential(*layers)

        # Dueling DQN architecture
        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_sizes[-1], 32), nn.ReLU(), nn.Linear(32, 1)
        )

        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_sizes[-1], 32), nn.ReLU(), nn.Linear(32, action_size)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            state: Batch of state vectors [batch_size, state_size]

        Returns:
            Q-values for each action [batch_size, action_size]
        """
        # Handle single sample (no batch dimension)
        if state.dim() == 1:
            state = state.unsqueeze(0)

        features = self.feature_layers(state)

        # Dueling architecture combines value and advantage
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a')))
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)

        return q_values


class ReplayBuffer:
    """Experience replay buffer for DQN training."""

    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Store a transition."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple:
        """Sample a batch of transitions."""
        batch = random.sample(self.buffer, batch_size)

        states = np.array([t[0] for t in batch])
        actions = np.array([t[1] for t in batch])
        rewards = np.array([t[2] for t in batch])
        next_states = np.array([t[3] for t in batch])
        dones = np.array([t[4] for t in batch])

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """Prioritized experience replay for better sample efficiency."""

    def __init__(self, capacity: int = 100000, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = []
        self.position = 0

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        td_error: float = 1.0,
    ):
        """Store a transition with priority."""
        priority = (abs(td_error) + 1e-5) ** self.alpha

        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
            self.priorities.append(priority)
        else:
            self.buffer[self.position] = (state, action, reward, next_state, done)
            self.priorities[self.position] = priority

        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int, beta: float = 0.4) -> Tuple:
        """Sample based on priorities."""
        if len(self.buffer) < batch_size:
            return None

        priorities = np.array(self.priorities[: len(self.buffer)])
        probs = priorities / priorities.sum()

        indices = np.random.choice(len(self.buffer), batch_size, p=probs, replace=False)

        # Importance sampling weights
        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        weights /= weights.max()

        batch = [self.buffer[i] for i in indices]

        states = np.array([t[0] for t in batch])
        actions = np.array([t[1] for t in batch])
        rewards = np.array([t[2] for t in batch])
        next_states = np.array([t[3] for t in batch])
        dones = np.array([t[4] for t in batch])

        return states, actions, rewards, next_states, dones, indices, weights

    def update_priorities(self, indices: List[int], td_errors: np.ndarray):
        """Update priorities based on TD errors."""
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = (abs(td_error) + 1e-5) ** self.alpha

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    """
    Deep Q-Network Agent for route optimization.

    Features:
    - Dueling DQN architecture
    - Double DQN for stable learning
    - Prioritized experience replay
    - Epsilon-greedy exploration with decay
    """

    def __init__(
        self,
        state_size: int,
        action_size: int,
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        batch_size: int = 64,
        target_update_freq: int = 100,
        device: Optional[str] = None,
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        # Device setup
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Networks
        self.policy_net = DQNetwork(state_size, action_size).to(self.device)
        self.target_net = DQNetwork(state_size, action_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)

        # Replay buffer
        self.memory = PrioritizedReplayBuffer(capacity=100000)

        # Training stats
        self.training_step = 0
        self.episode_rewards: List[float] = []
        self.losses: List[float] = []

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Current state vector
            training: If True, use epsilon-greedy; if False, use greedy

        Returns:
            Selected action index
        """
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).to(self.device)
            self.policy_net.eval()
            q_values = self.policy_net(state_tensor)
            self.policy_net.train()
            return q_values.argmax().item()

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Get Q-values for all actions given a state."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).to(self.device)
            self.policy_net.eval()
            q_values = self.policy_net(state_tensor)
            return q_values.cpu().numpy().flatten()

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Store experience in replay buffer."""
        self.memory.push(state, action, reward, next_state, done)

    def train_step(self) -> Optional[float]:
        """
        Perform one training step.

        Returns:
            Loss value if training occurred, None otherwise
        """
        if len(self.memory) < self.batch_size:
            return None

        # Sample from prioritized replay buffer
        sample = self.memory.sample(self.batch_size)
        if sample is None:
            return None

        states, actions, rewards, next_states, dones, indices, weights = sample

        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)

        # Current Q values
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1))

        # Double DQN: use policy net to select action, target net to evaluate
        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(1)
            next_q = self.target_net(next_states).gather(1, next_actions.unsqueeze(1))
            target_q = (
                rewards.unsqueeze(1) + (1 - dones.unsqueeze(1)) * self.gamma * next_q
            )

        # TD errors for priority update
        td_errors = (current_q - target_q).detach().cpu().numpy().flatten()
        self.memory.update_priorities(indices, td_errors)

        # Weighted loss
        loss = (
            weights.unsqueeze(1)
            * F.smooth_l1_loss(current_q, target_q, reduction="none")
        ).mean()

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        self.training_step += 1
        self.losses.append(loss.item())

        # Update target network
        if self.training_step % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return loss.item()

    def save(self, path: str):
        """Save model and training state."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "training_step": self.training_step,
                "config": {
                    "state_size": self.state_size,
                    "action_size": self.action_size,
                    "gamma": self.gamma,
                    "epsilon_end": self.epsilon_end,
                    "epsilon_decay": self.epsilon_decay,
                    "batch_size": self.batch_size,
                },
            },
            path,
        )

        print(f"Model saved to {path}")

    def load(self, path: str):
        """Load model and training state."""
        checkpoint = torch.load(path, map_location=self.device)

        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint["epsilon"]
        self.training_step = checkpoint["training_step"]

        print(f"Model loaded from {path}")
        print(f"  Epsilon: {self.epsilon:.4f}")
        print(f"  Training steps: {self.training_step}")

    def get_training_stats(self) -> Dict:
        """Get training statistics."""
        return {
            "training_step": self.training_step,
            "epsilon": round(self.epsilon, 4),
            "avg_loss": round(np.mean(self.losses[-100:]), 4) if self.losses else 0,
            "memory_size": len(self.memory),
            "avg_episode_reward": (
                round(np.mean(self.episode_rewards[-100:]), 3)
                if self.episode_rewards
                else 0
            ),
        }


class RouteSelectionAgent(DQNAgent):
    """
    Specialized agent for route selection with additional features.

    Extends DQN with:
    - Route-aware exploration (prefer unexplored routes)
    - Confidence estimation
    - Explainable decisions
    """

    def __init__(self, state_size: int, action_size: int, **kwargs):
        super().__init__(state_size, action_size, **kwargs)

        # Track route selection frequency
        self.route_counts = np.zeros(action_size)

    def select_action_with_confidence(
        self, state: np.ndarray, training: bool = True
    ) -> Tuple[int, float, np.ndarray]:
        """
        Select action and return confidence scores.

        Returns:
            action: Selected action index
            confidence: Confidence in selection (0-1)
            q_values: Q-values for all actions
        """
        q_values = self.get_q_values(state)

        # Softmax for probability distribution
        q_exp = np.exp(q_values - np.max(q_values))
        probs = q_exp / q_exp.sum()

        if training and random.random() < self.epsilon:
            # Exploration: prefer less-selected routes
            exploration_bonus = 1.0 / (self.route_counts + 1)
            exploration_bonus /= exploration_bonus.sum()

            combined_probs = 0.5 * probs + 0.5 * exploration_bonus
            action = np.random.choice(len(combined_probs), p=combined_probs)
            confidence = combined_probs[action]
        else:
            action = np.argmax(q_values)
            confidence = probs[action]

        self.route_counts[action] += 1

        return action, float(confidence), q_values

    def get_decision_explanation(
        self, state: np.ndarray, action: int, route_names: List[str]
    ) -> Dict:
        """
        Generate explanation for a decision.

        Args:
            state: State that was used for decision
            action: Selected action
            route_names: Names of candidate routes

        Returns:
            Explanation dictionary
        """
        q_values = self.get_q_values(state)

        # Softmax probabilities
        q_exp = np.exp(q_values - np.max(q_values))
        probs = q_exp / q_exp.sum()

        # Rank routes by Q-value
        rankings = np.argsort(q_values)[::-1]

        explanation = {
            "selected_route": (
                route_names[action] if action < len(route_names) else f"Route {action}"
            ),
            "confidence": round(float(probs[action]), 3),
            "q_value": round(float(q_values[action]), 3),
            "route_rankings": [
                {
                    "rank": i + 1,
                    "route": route_names[r] if r < len(route_names) else f"Route {r}",
                    "q_value": round(float(q_values[r]), 3),
                    "probability": round(float(probs[r]), 3),
                }
                for i, r in enumerate(rankings)
            ],
            "epsilon": round(self.epsilon, 4),
            "was_exploration": self.epsilon > random.random(),
        }

        return explanation

    def reset_route_counts(self):
        """Reset route selection counts (call per user/session)."""
        self.route_counts = np.zeros(self.action_size)


if __name__ == "__main__":
    # Test the DQN agent
    state_size = 59  # 5 routes * 11 features + 4 temporal
    action_size = 5  # 5 candidate routes

    agent = RouteSelectionAgent(
        state_size=state_size,
        action_size=action_size,
        learning_rate=1e-4,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
    )

    print(f"Agent created on device: {agent.device}")
    print(f"Policy network: {agent.policy_net}")

    # Test action selection
    test_state = np.random.randn(state_size).astype(np.float32)
    action, confidence, q_values = agent.select_action_with_confidence(test_state)

    print(f"\nTest state shape: {test_state.shape}")
    print(f"Selected action: {action}")
    print(f"Confidence: {confidence:.3f}")
    print(f"Q-values: {q_values}")

    # Test explanation
    route_names = [
        "Via Highway",
        "Via City Center",
        "Via Ring Road",
        "Via Canal",
        "Via Bypass",
    ]
    explanation = agent.get_decision_explanation(test_state, action, route_names)
    print(f"\nDecision explanation:")
    print(json.dumps(explanation, indent=2))
