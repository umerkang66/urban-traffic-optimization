"""
Training Script for DQN Route Optimization Agent
=================================================
Train the RL agent using the custom environment.
Includes logging, checkpointing, and evaluation.
"""

import os
import sys
import argparse
import numpy as np
import torch
from datetime import datetime
from pathlib import Path
import json
from typing import Dict, List, Optional
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.environment import RouteOptimizationEnv, MultiRouteEnv
from src.optimization.dqn_agent import RouteSelectionAgent
from src.optimization.reward import RewardWeights


class TrainingLogger:
    """Logger for training metrics."""

    def __init__(self, log_dir: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.losses: List[float] = []
        self.epsilons: List[float] = []

        # Log file
        self.log_file = self.log_dir / "training_log.json"

    def log_episode(
        self,
        episode: int,
        reward: float,
        length: int,
        loss: Optional[float],
        epsilon: float,
        info: Dict,
    ):
        """Log episode metrics."""
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)
        if loss is not None:
            self.losses.append(loss)
        self.epsilons.append(epsilon)

        # Save periodically
        if episode % 100 == 0:
            self.save()

    def get_stats(self, window: int = 100) -> Dict:
        """Get recent statistics."""
        recent_rewards = self.episode_rewards[-window:] if self.episode_rewards else [0]
        recent_losses = self.losses[-window:] if self.losses else [0]

        return {
            "avg_reward": np.mean(recent_rewards),
            "std_reward": np.std(recent_rewards),
            "max_reward": np.max(recent_rewards),
            "min_reward": np.min(recent_rewards),
            "avg_loss": np.mean(recent_losses),
            "total_episodes": len(self.episode_rewards),
            "epsilon": self.epsilons[-1] if self.epsilons else 1.0,
        }

    def save(self):
        """Save logs to file."""
        data = {
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "losses": self.losses,
            "epsilons": self.epsilons,
            "timestamp": datetime.now().isoformat(),
        }
        with open(self.log_file, "w") as f:
            json.dump(data, f)

    def load(self):
        """Load logs from file."""
        if self.log_file.exists():
            with open(self.log_file, "r") as f:
                data = json.load(f)
            self.episode_rewards = data.get("episode_rewards", [])
            self.episode_lengths = data.get("episode_lengths", [])
            self.losses = data.get("losses", [])
            self.epsilons = data.get("epsilons", [])


def train_agent(
    num_episodes: int = 5000,
    k_routes: int = 5,
    batch_size: int = 64,
    learning_rate: float = 1e-4,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.01,
    epsilon_decay: float = 0.995,
    target_update_freq: int = 100,
    save_freq: int = 500,
    eval_freq: int = 100,
    log_dir: str = None,
    model_dir: str = None,
    resume: bool = False,
):
    """
    Train the DQN agent for route optimization.

    Args:
        num_episodes: Total training episodes
        k_routes: Number of candidate routes
        batch_size: Batch size for training
        learning_rate: Learning rate
        gamma: Discount factor
        epsilon_start: Starting exploration rate
        epsilon_end: Minimum exploration rate
        epsilon_decay: Exploration decay rate
        target_update_freq: How often to update target network
        save_freq: How often to save checkpoints
        eval_freq: How often to evaluate
        log_dir: Directory for logs
        model_dir: Directory for model checkpoints
        resume: Whether to resume from checkpoint
    """

    # Setup directories
    if log_dir is None:
        log_dir = PROJECT_ROOT / "models" / "optimization" / "logs"
    if model_dir is None:
        model_dir = PROJECT_ROOT / "models" / "optimization"

    log_dir = Path(log_dir)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Initialize environment
    print("Initializing environment...")
    env = RouteOptimizationEnv(k_routes=k_routes)

    # Calculate state/action sizes
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    print(f"State size: {state_size}")
    print(f"Action size: {action_size}")

    # Initialize agent
    print("Initializing agent...")
    agent = RouteSelectionAgent(
        state_size=state_size,
        action_size=action_size,
        learning_rate=learning_rate,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay,
        batch_size=batch_size,
        target_update_freq=target_update_freq,
    )

    # Resume from checkpoint if requested
    start_episode = 0
    checkpoint_path = model_dir / "dqn_checkpoint.pth"
    if resume and checkpoint_path.exists():
        print(f"Resuming from {checkpoint_path}")
        agent.load(str(checkpoint_path))
        start_episode = agent.training_step // 10  # Approximate

    # Initialize logger
    logger = TrainingLogger(str(log_dir))
    if resume:
        logger.load()

    print(f"\nStarting training from episode {start_episode}...")
    print(f"Device: {agent.device}")
    print("-" * 50)

    # Training loop
    best_avg_reward = float("-inf")

    for episode in tqdm(range(start_episode, num_episodes), desc="Training"):
        # Reset environment
        state, info = env.reset()
        episode_reward = 0
        episode_loss = []
        done = False

        while not done:
            # Select action
            action = agent.select_action(state, training=True)

            # Take step
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Store transition
            agent.store_transition(state, action, reward, next_state, done)

            # Train
            loss = agent.train_step()
            if loss is not None:
                episode_loss.append(loss)

            episode_reward += reward
            state = next_state

        # Log episode
        avg_loss = np.mean(episode_loss) if episode_loss else None
        logger.log_episode(
            episode=episode,
            reward=episode_reward,
            length=env.current_step,
            loss=avg_loss,
            epsilon=agent.epsilon,
            info=info,
        )

        # Track rewards
        agent.episode_rewards.append(episode_reward)

        # Periodic evaluation
        if episode % eval_freq == 0 and episode > 0:
            stats = logger.get_stats()
            print(f"\nEpisode {episode}:")
            print(
                f"  Avg Reward (100 ep): {stats['avg_reward']:.3f} ± {stats['std_reward']:.3f}"
            )
            print(f"  Avg Loss: {stats['avg_loss']:.4f}")
            print(f"  Epsilon: {stats['epsilon']:.4f}")
            print(f"  Memory: {len(agent.memory)}")

            # Save best model
            if stats["avg_reward"] > best_avg_reward:
                best_avg_reward = stats["avg_reward"]
                agent.save(str(model_dir / "dqn_best.pth"))
                print(f"  New best model saved! Avg reward: {best_avg_reward:.3f}")

        # Periodic checkpoint
        if episode % save_freq == 0 and episode > 0:
            agent.save(str(model_dir / "dqn_checkpoint.pth"))
            logger.save()

    # Final save
    agent.save(str(model_dir / "dqn_final.pth"))
    logger.save()

    print("\n" + "=" * 50)
    print("Training completed!")
    print(f"Final stats: {logger.get_stats()}")
    print(f"Models saved to: {model_dir}")
    print(f"Logs saved to: {log_dir}")

    return agent, logger


def evaluate_agent(
    agent: RouteSelectionAgent,
    num_episodes: int = 100,
    k_routes: int = 5,
    render: bool = False,
) -> Dict:
    """
    Evaluate trained agent.

    Returns evaluation metrics.
    """
    env = RouteOptimizationEnv(
        k_routes=k_routes, render_mode="human" if render else None
    )

    rewards = []
    times_selected = {i: 0 for i in range(k_routes)}
    risk_levels = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}

    for _ in tqdm(range(num_episodes), desc="Evaluating"):
        state, info = env.reset()
        done = False
        episode_reward = 0

        while not done:
            action, confidence, q_values = agent.select_action_with_confidence(
                state, training=False
            )
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_reward += reward
            state = next_state

            # Track metrics
            times_selected[action] = times_selected.get(action, 0) + 1
            risk_level = info.get("risk", 0)
            if risk_level < 0.3:
                risk_levels["LOW"] += 1
            elif risk_level < 0.5:
                risk_levels["MEDIUM"] += 1
            elif risk_level < 0.75:
                risk_levels["HIGH"] += 1
            else:
                risk_levels["CRITICAL"] += 1

        rewards.append(episode_reward)

    env.close()

    return {
        "avg_reward": np.mean(rewards),
        "std_reward": np.std(rewards),
        "max_reward": np.max(rewards),
        "min_reward": np.min(rewards),
        "route_distribution": times_selected,
        "risk_distribution": risk_levels,
        "num_episodes": num_episodes,
    }


def compare_with_baseline(
    agent: RouteSelectionAgent, num_episodes: int = 100, k_routes: int = 5
) -> Dict:
    """
    Compare trained agent with baseline strategies.
    """
    env = RouteOptimizationEnv(k_routes=k_routes)

    results = {"rl_agent": [], "random": [], "always_shortest": [], "always_safest": []}

    for _ in tqdm(range(num_episodes), desc="Comparing"):
        state, info = env.reset()

        # Get route risks for baseline comparison
        route_risks = [
            env.route_risks[i]["average_risk"] if i < len(env.route_risks) else 1.0
            for i in range(k_routes)
        ]
        route_times = [
            (
                env.candidate_routes[i][1]
                if i < len(env.candidate_routes)
                else float("inf")
            )
            for i in range(k_routes)
        ]

        # RL agent decision
        rl_action = agent.select_action(state, training=False)
        _, rl_reward, _, _, _ = env.step(rl_action)
        results["rl_agent"].append(rl_reward)

        # Reset for baseline comparisons
        state, _ = env.reset()

        # Random baseline
        random_action = np.random.randint(0, min(k_routes, len(env.candidate_routes)))
        _, random_reward, _, _, _ = env.step(random_action)
        results["random"].append(random_reward)

        state, _ = env.reset()

        # Always shortest time
        shortest_action = np.argmin(route_times[: len(env.candidate_routes)])
        _, shortest_reward, _, _, _ = env.step(shortest_action)
        results["always_shortest"].append(shortest_reward)

        state, _ = env.reset()

        # Always safest (lowest risk)
        safest_action = np.argmin(route_risks[: len(env.candidate_routes)])
        _, safest_reward, _, _, _ = env.step(safest_action)
        results["always_safest"].append(safest_reward)

    env.close()

    comparison = {}
    for strategy, rewards in results.items():
        comparison[strategy] = {
            "avg_reward": np.mean(rewards),
            "std_reward": np.std(rewards),
            "total_reward": np.sum(rewards),
        }

    return comparison


def main():
    parser = argparse.ArgumentParser(description="Train DQN Route Optimization Agent")

    parser.add_argument(
        "--episodes", type=int, default=5000, help="Number of training episodes"
    )
    parser.add_argument(
        "--k-routes", type=int, default=5, help="Number of candidate routes"
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument(
        "--epsilon-start", type=float, default=1.0, help="Starting epsilon"
    )
    parser.add_argument(
        "--epsilon-end", type=float, default=0.01, help="Minimum epsilon"
    )
    parser.add_argument(
        "--epsilon-decay", type=float, default=0.995, help="Epsilon decay"
    )
    parser.add_argument("--save-freq", type=int, default=500, help="Save frequency")
    parser.add_argument(
        "--eval-freq", type=int, default=100, help="Evaluation frequency"
    )
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument(
        "--evaluate-only", action="store_true", help="Only evaluate existing model"
    )
    parser.add_argument(
        "--model-path", type=str, default=None, help="Path to model for evaluation"
    )

    args = parser.parse_args()

    if args.evaluate_only:
        # Evaluation mode
        model_path = args.model_path or str(
            PROJECT_ROOT / "models" / "optimization" / "dqn_best.pth"
        )

        if not Path(model_path).exists():
            print(f"Model not found at {model_path}")
            return

        # Load agent
        env = RouteOptimizationEnv(k_routes=args.k_routes)
        state_size = env.observation_space.shape[0]
        action_size = env.action_space.n

        agent = RouteSelectionAgent(
            state_size=state_size,
            action_size=action_size,
            epsilon_start=0.0,
            epsilon_end=0.0,
        )
        agent.load(model_path)

        # Evaluate
        print("\nEvaluating agent...")
        eval_results = evaluate_agent(agent, num_episodes=100, k_routes=args.k_routes)
        print("\nEvaluation Results:")
        print(json.dumps(eval_results, indent=2))

        # Compare with baselines
        print("\nComparing with baselines...")
        comparison = compare_with_baseline(
            agent, num_episodes=100, k_routes=args.k_routes
        )
        print("\nComparison Results:")
        for strategy, metrics in comparison.items():
            print(f"  {strategy}: avg_reward = {metrics['avg_reward']:.3f}")

    else:
        # Training mode
        agent, logger = train_agent(
            num_episodes=args.episodes,
            k_routes=args.k_routes,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            gamma=args.gamma,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            epsilon_decay=args.epsilon_decay,
            save_freq=args.save_freq,
            eval_freq=args.eval_freq,
            resume=args.resume,
        )

        # Final evaluation
        print("\nFinal evaluation...")
        eval_results = evaluate_agent(agent, num_episodes=100, k_routes=args.k_routes)
        print("\nFinal Evaluation Results:")
        print(json.dumps(eval_results, indent=2))

        # Baseline comparison
        print("\nBaseline comparison...")
        comparison = compare_with_baseline(
            agent, num_episodes=100, k_routes=args.k_routes
        )
        print("\nComparison Results:")
        for strategy, metrics in comparison.items():
            print(f"  {strategy}: avg_reward = {metrics['avg_reward']:.3f}")


if __name__ == "__main__":
    main()
