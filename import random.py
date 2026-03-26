import random
from collections import deque
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# -----------------------------
# 1) Grid World Environment
# -----------------------------
class GridWorldEnv:
    """
    Custom Grid World environment.

    - Grid size is configurable (default: 5x5)
    - States are normalized (row, col) coordinates in [0, 1]
    - Actions: 0=up, 1=down, 2=left, 3=right
    - Rewards:
        +10 for reaching goal
        -1 per step
        -10 for hitting obstacle
    """

    def __init__(
        self,
        size: int = 5,
        start: Tuple[int, int] = (0, 0),
        goal: Tuple[int, int] = (4, 4),
        obstacles: List[Tuple[int, int]] = None,
        max_steps: int = None,
    ):
        self.size = size
        self.start = start
        self.goal = goal
        self.obstacles = set(obstacles if obstacles is not None else [(1, 1), (2, 1), (3, 3)])
        self.max_steps = max_steps if max_steps is not None else size * size * 2

        self.action_space = 4  # up, down, left, right
        self.state_dim = 2     # (row, col) normalized
        self.reset()

    def reset(self) -> np.ndarray:
        """Reset environment to start state."""
        self.agent_pos = self.start
        self.steps_taken = 0
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        """Return normalized state representation."""
        r, c = self.agent_pos
        if self.size == 1:
            return np.array([0.0, 0.0], dtype=np.float32)
        return np.array([r / (self.size - 1), c / (self.size - 1)], dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """
        Take one action in the environment.

        Returns:
            next_state, reward, done
        """
        self.steps_taken += 1
        r, c = self.agent_pos

        # Move according to action
        if action == 0:      # up
            nr, nc = r - 1, c
        elif action == 1:    # down
            nr, nc = r + 1, c
        elif action == 2:    # left
            nr, nc = r, c - 1
        elif action == 3:    # right
            nr, nc = r, c + 1
        else:
            raise ValueError(f"Invalid action: {action}")

        # Keep agent inside bounds
        nr = np.clip(nr, 0, self.size - 1)
        nc = np.clip(nc, 0, self.size - 1)
        candidate_pos = (int(nr), int(nc))

        # Default step penalty
        reward = -1.0
        done = False

        # Obstacle logic
        if candidate_pos in self.obstacles:
            reward = -10.0
            # Agent stays in current cell if obstacle encountered
            candidate_pos = self.agent_pos
        else:
            self.agent_pos = candidate_pos

        # Goal logic
        if self.agent_pos == self.goal:
            reward = 10.0
            done = True

        # Episode timeout
        if self.steps_taken >= self.max_steps:
            done = True

        return self._get_state(), reward, done

    def render(self, path: List[Tuple[int, int]] = None):
        """Print grid and optional path to console."""
        grid = [["." for _ in range(self.size)] for _ in range(self.size)]

        for (r, c) in self.obstacles:
            grid[r][c] = "X"

        sr, sc = self.start
        gr, gc = self.goal
        ar, ac = self.agent_pos

        grid[sr][sc] = "S"
        grid[gr][gc] = "G"
        grid[ar][ac] = "A"

        if path:
            for (r, c) in path:
                if (r, c) not in [self.start, self.goal] and (r, c) not in self.obstacles:
                    grid[r][c] = "*"

        print("\nGrid World:")
        for row in grid:
            print(" ".join(row))
        print()


# -----------------------------
# 2) Replay Buffer (Memory)
# -----------------------------
class ReplayBuffer:
    """
    Experience replay buffer for storing transitions:
    (state, action, reward, next_state, done)
    """

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# -----------------------------
# 3) DQN Model
# -----------------------------
class DQN(nn.Module):
    """Simple feed-forward neural network for Q-value approximation."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# -----------------------------
# 4) DQN Agent
# -----------------------------
class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        buffer_capacity: int = 10000,
        batch_size: int = 64,
        target_update_freq: int = 20,
        device: str = None,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.learn_step = 0

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()

        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        """
        Epsilon-greedy action selection.
        If greedy=True, selects argmax action without exploration.
        """
        if (not greedy) and (random.random() < self.epsilon):
            return random.randrange(self.action_dim)

        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self):
        """One training step using sampled mini-batch and Bellman update."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        states_t = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Current Q(s,a)
        q_values = self.policy_net(states_t).gather(1, actions_t)

        # Target Q using Bellman equation:
        # y = r + gamma * max_a' Q_target(s', a') * (1 - done)
        with torch.no_grad():
            max_next_q = self.target_net(next_states_t).max(dim=1, keepdim=True)[0]
            target_q = rewards_t + self.gamma * max_next_q * (1.0 - dones_t)

        loss = self.criterion(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.learn_step += 1
        if self.learn_step % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


# -----------------------------
# 5) Helper Functions
# -----------------------------
def evaluate_greedy_path(env: GridWorldEnv, agent: DQNAgent, max_steps: int = 50):
    """
    Run one greedy episode to inspect learned behavior.
    Returns:
        reached_goal, path, total_reward
    """
    state = env.reset()
    path = [env.agent_pos]
    total_reward = 0.0

    for _ in range(max_steps):
        action = agent.select_action(state, greedy=True)
        next_state, reward, done = env.step(action)
        total_reward += reward
        path.append(env.agent_pos)
        state = next_state
        if done:
            break

    reached_goal = env.agent_pos == env.goal
    return reached_goal, path, total_reward


def plot_rewards(rewards: List[float]):
    """Plot rewards vs episodes."""
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, label="Episode Reward")
    window = min(20, len(rewards))
    if window > 1:
        moving_avg = np.convolve(rewards, np.ones(window) / window, mode="valid")
        plt.plot(range(window - 1, len(rewards)), moving_avg, label=f"{window}-Episode Moving Avg")
    plt.title("DQN Training: Rewards vs Episodes")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# -----------------------------
# 6) Main Training Loop
# -----------------------------
def main():
    # Reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    # Environment configuration
    grid_size = 5
    start = (0, 0)
    goal = (4, 4)
    obstacles = [(1, 1), (2, 1), (3, 3)]

    env = GridWorldEnv(
        size=grid_size,
        start=start,
        goal=goal,
        obstacles=obstacles,
        max_steps=50,
    )

    # Agent configuration
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=env.action_space,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        buffer_capacity=5000,
        batch_size=64,
        target_update_freq=20,
    )

    # Training settings
    num_episodes = 400
    episode_rewards = []

    print("Starting DQN training...\n")
    for episode in range(1, num_episodes + 1):
        state = env.reset()
        total_reward = 0.0
        losses = []

        done = False
        while not done:
            # Epsilon-greedy action
            action = agent.select_action(state)

            # Environment transition
            next_state, reward, done = env.step(action)

            # Store in replay buffer
            agent.store_transition(state, action, reward, next_state, done)

            # Train from mini-batch
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)

            state = next_state
            total_reward += reward

        # Decay epsilon after each episode
        agent.decay_epsilon()
        episode_rewards.append(total_reward)

        # Progress logs
        if episode % 20 == 0 or episode == 1:
            avg_reward = np.mean(episode_rewards[-20:]) if len(episode_rewards) >= 20 else np.mean(episode_rewards)
            avg_loss = np.mean(losses) if losses else 0.0
            print(
                f"Episode {episode:3d}/{num_episodes} | "
                f"Episode Reward: {total_reward:6.2f} | "
                f"Avg(Last20): {avg_reward:6.2f} | "
                f"Epsilon: {agent.epsilon:6.3f} | "
                f"Loss: {avg_loss:8.4f}"
            )

    print("\nTraining complete.\n")

    # -----------------------------
    # 7) Demonstration after training
    # -----------------------------
    reached_goal, path, eval_reward = evaluate_greedy_path(env, agent, max_steps=50)

    print("Greedy evaluation after training:")
    print(f"Reached goal: {reached_goal}")
    print(f"Evaluation total reward: {eval_reward:.2f}")
    print(f"Final optimized path ({len(path)} steps including start):")
    print(path)
    print()

    env.render(path=path)

    # -----------------------------
    # 8) Visualization
    # -----------------------------
    plot_rewards(episode_rewards)


if __name__ == "__main__":
    main()