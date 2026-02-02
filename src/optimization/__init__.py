"""
Route Optimization Module
=========================
Smart Route Advisor using Deep Reinforcement Learning.

This module provides:
- Road network graph representation
- Risk scoring from multiple sources (Anomaly, Social, Weather, LSTM)
- DQN-based route selection agent
- CLI demo for terminal-based interaction

Components:
- road_network: Graph-based road network for Lahore
- risk_scorer: Aggregates risks from all modules
- environment: Gymnasium RL environment
- dqn_agent: Deep Q-Network for route selection
- reward: Multi-objective reward function
- route_advisor: Main API for recommendations
- explainer: Human-readable explanations
- demo_cli: Terminal-based CLI demo
- train_rl: Training script

Usage:
    from src.optimization import RouteAdvisor

    advisor = RouteAdvisor()
    result = advisor.get_recommendation(
        origin=(31.5204, 74.3587),
        destination=(31.4697, 74.2728)
    )
    print(result.explanation)

Demo:
    python -m src.optimization.demo_cli

Training:
    python -m src.optimization.train_rl --episodes 5000
"""

from .road_network import RoadNetwork, RoadSegment, Intersection, create_lahore_network
from .risk_scorer import RiskScorer, RiskFactors, create_risk_scorer
from .reward import RewardCalculator, RewardWeights, AdaptiveRewardCalculator
from .dqn_agent import DQNAgent, RouteSelectionAgent, DQNetwork, ReplayBuffer
from .environment import RouteOptimizationEnv, MultiRouteEnv
from .route_advisor import (
    RouteAdvisor,
    RouteRecommendation,
    RouteAdvisorResponse,
    create_route_advisor,
)
from .explainer import RouteExplainer, ExplanationConfig, create_explainer

__all__ = [
    # Road Network
    "RoadNetwork",
    "RoadSegment",
    "Intersection",
    "create_lahore_network",
    # Risk Scoring
    "RiskScorer",
    "RiskFactors",
    "create_risk_scorer",
    # Reward
    "RewardCalculator",
    "RewardWeights",
    "AdaptiveRewardCalculator",
    # RL Agent
    "DQNAgent",
    "RouteSelectionAgent",
    "DQNetwork",
    "ReplayBuffer",
    # Environment
    "RouteOptimizationEnv",
    "MultiRouteEnv",
    # Main API
    "RouteAdvisor",
    "RouteRecommendation",
    "RouteAdvisorResponse",
    "create_route_advisor",
    # Explainer
    "RouteExplainer",
    "ExplanationConfig",
    "create_explainer",
]

__version__ = "1.0.0"
__author__ = "Urban Traffic Optimization Team"
