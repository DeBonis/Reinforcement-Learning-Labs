#!/usr/bin/env python3
import argparse
import collections
import os
from typing import Tuple, Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import npfl139
npfl139.require_version("2425.8")

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--env", default="HalfCheetah-v5", type=str, help="Environment.")
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")
parser.add_argument("--seed", default=None, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# For these and any other arguments you add, ReCodEx will keep your default value.
parser.add_argument("--batch_size", default=256, type=int, help="Batch size.")
parser.add_argument("--buffer_size", default=1000000, type=int, help="Replay buffer size.")
parser.add_argument("--gamma", default=0.99, type=float, help="Discount factor.")
parser.add_argument("--hidden_size", default=256, type=int, help="Hidden layer size.")
parser.add_argument("--learning_rate", default=1e-3, type=float, help="Learning rate.")
parser.add_argument("--polyak", default=0.995, type=float, help="Target network update rate.")
parser.add_argument("--alpha", default=0.2, type=float, help="Entropy regularization coefficient.")
parser.add_argument("--auto_alpha", default=True, action="store_true", help="Automatic alpha tuning.")
parser.add_argument("--episodes", default=1000, type=int, help="Training episodes.")
parser.add_argument("--start_steps", default=10000, type=int, help="Random action steps.")
parser.add_argument("--update_after", default=1000, type=int, help="Start updates after.")
parser.add_argument("--update_every", default=50, type=int, help="Update frequency.")
parser.add_argument("--model_path", default="cheetah_sac_model.pth", type=str, help="Model save path.")


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, size: int):
        self.obs_buf = np.zeros((size, obs_dim), dtype=np.float32)
        self.obs2_buf = np.zeros((size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros((size, act_dim), dtype=np.float32)
        self.rew_buf = np.zeros(size, dtype=np.float32)
        self.done_buf = np.zeros(size, dtype=np.float32)
        self.ptr, self.size, self.max_size = 0, 0, size

    def store(self, obs, act, rew, next_obs, done):
        self.obs_buf[self.ptr] = obs
        self.obs2_buf[self.ptr] = next_obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.done_buf[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample_batch(self, batch_size: int):
        idxs = np.random.randint(0, self.size, size=batch_size)
        batch = dict(obs=self.obs_buf[idxs],
                     obs2=self.obs2_buf[idxs],
                     act=self.act_buf[idxs],
                     rew=self.rew_buf[idxs],
                     done=self.done_buf[idxs])
        return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in batch.items()}


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_size: int, act_limit: float):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.mu = nn.Linear(hidden_size, act_dim)
        self.log_std = nn.Linear(hidden_size, act_dim)
        self.act_limit = act_limit
        self.LOG_STD_MIN = -20
        self.LOG_STD_MAX = 2

    def forward(self, obs, deterministic=False, with_logprob=True):
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        mu = self.mu(x)
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = torch.exp(log_std)

        # Pre-squash distribution and sample
        pi_distribution = torch.distributions.Normal(mu, std)
        if deterministic:
            pi_action = mu
        else:
            pi_action = pi_distribution.rsample()

        if with_logprob:
            logp_pi = pi_distribution.log_prob(pi_action).sum(axis=-1)
            # Correction for Tanh squashing
            logp_pi -= (2 * (np.log(2) - pi_action - F.softplus(-2 * pi_action))).sum(axis=1)
        else:
            logp_pi = None

        pi_action = torch.tanh(pi_action)
        pi_action = self.act_limit * pi_action

        return pi_action, logp_pi


class Critic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_size: int):
        super().__init__()
        # Q1 architecture
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )
        # Q2 architecture
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, obs, act):
        q_input = torch.cat([obs, act], dim=-1)
        q1 = self.q1(q_input).squeeze(-1)
        q2 = self.q2(q_input).squeeze(-1)
        return q1, q2


class SAC:
    def __init__(self, obs_dim: int, act_dim: int, act_limit: float, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Actor network
        self.actor = Actor(obs_dim, act_dim, args.hidden_size, act_limit).to(self.device)
        
        # Critic networks
        self.critic = Critic(obs_dim, act_dim, args.hidden_size).to(self.device)
        self.critic_target = Critic(obs_dim, act_dim, args.hidden_size).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # Freeze target networks
        for p in self.critic_target.parameters():
            p.requires_grad = False
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=args.learning_rate)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=args.learning_rate)
        
        # Automatic entropy tuning
        if args.auto_alpha:
            self.target_entropy = -act_dim
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=args.learning_rate)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = args.alpha

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        with torch.no_grad():
            obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            action, _ = self.actor(obs, deterministic, with_logprob=False)
            return action.cpu().numpy()

    def update(self, replay_buffer: ReplayBuffer):
        data = replay_buffer.sample_batch(self.args.batch_size)
        
        # Move data to device
        for k in data:
            data[k] = data[k].to(self.device)

        # Update critic
        with torch.no_grad():
            # Target actions come from current policy
            a2, logp_a2 = self.actor(data['obs2'])
            
            # Target Q-values
            q1_targ, q2_targ = self.critic_target(data['obs2'], a2)
            q_targ = torch.min(q1_targ, q2_targ)
            
            # Bellman backup
            backup = data['rew'] + self.args.gamma * (1 - data['done']) * (q_targ - self.alpha * logp_a2)

        # Critic loss
        q1, q2 = self.critic(data['obs'], data['act'])
        loss_q1 = F.mse_loss(q1, backup)
        loss_q2 = F.mse_loss(q2, backup)
        loss_q = loss_q1 + loss_q2

        self.critic_optimizer.zero_grad()
        loss_q.backward()
        self.critic_optimizer.step()

        # Update actor
        a, logp_a = self.actor(data['obs'])
        q1_pi, q2_pi = self.critic(data['obs'], a)
        q_pi = torch.min(q1_pi, q2_pi)

        # Actor loss
        loss_pi = (self.alpha * logp_a - q_pi).mean()

        self.actor_optimizer.zero_grad()
        loss_pi.backward()
        self.actor_optimizer.step()

        # Update alpha
        if self.args.auto_alpha:
            alpha_loss = -(self.log_alpha * (logp_a + self.target_entropy).detach()).mean()
            
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            
            self.alpha = self.log_alpha.exp().item()

        # Update target networks
        with torch.no_grad():
            for p, p_targ in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_targ.data.mul_(self.args.polyak)
                p_targ.data.add_(p.data, alpha=1 - self.args.polyak)

    def save(self, path: str):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'log_alpha': self.log_alpha if self.args.auto_alpha else None,
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        if self.args.auto_alpha and checkpoint['log_alpha'] is not None:
            self.log_alpha.data.copy_(checkpoint['log_alpha'].data)
            self.alpha = self.log_alpha.exp().item()


def main(env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
    # Set the random seed and the number of threads.
    npfl139.startup(args.seed, args.threads)
    npfl139.global_keras_initializers()  # Use Keras-style Xavier parameter initialization.

    # Get dimensions
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    act_limit = env.action_space.high[0]

    # Initialize SAC
    sac = SAC(obs_dim, act_dim, act_limit, args)

    def evaluate_episode(start_evaluation: bool = False, logging: bool = True) -> float:
        state = env.reset(options={"start_evaluation": start_evaluation, "logging": logging})[0]
        rewards, done = 0, False
        while not done:
            # Predict an action by using a greedy policy.
            action = sac.act(state, deterministic=True)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            rewards += reward
        return rewards

    # Evaluation in ReCodEx
    if args.recodex:
        # Load a pretrain model and perform evaluation.
        sac.load(args.model_path)
        while True:
            evaluate_episode(True)

    # Perform training
    replay_buffer = ReplayBuffer(obs_dim, act_dim, args.buffer_size)
    
    # Track returns
    returns = []
    total_steps = 0
    
    for episode in range(args.episodes):
        state = env.reset()[0]
        episode_reward = 0
        done = False
        
        while not done:
            # Select action
            if total_steps < args.start_steps:
                action = env.action_space.sample()
            else:
                action = sac.act(state)
            
            # Step
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            
            # Store transition
            replay_buffer.store(state, action, reward, next_state, float(done))
            
            # Update
            if total_steps >= args.update_after and total_steps % args.update_every == 0:
                for _ in range(args.update_every):
                    sac.update(replay_buffer)
            
            state = next_state
            total_steps += 1
        
        returns.append(episode_reward)
        
        # Logging
        if episode % 10 == 0:
            avg_return = np.mean(returns[-10:]) if len(returns) >= 10 else np.mean(returns)
            print(f"Episode {episode}, Steps {total_steps}, Return: {episode_reward:.1f}, "
                  f"Avg Return: {avg_return:.1f}, Alpha: {sac.alpha:.3f}")
        
        # Evaluate
        if episode % 50 == 0 and episode > 0:
            eval_returns = []
            for _ in range(5):
                eval_returns.append(evaluate_episode(logging=False))
            print(f"Evaluation Return: {np.mean(eval_returns):.1f} ± {np.std(eval_returns):.1f}")
            
            # Save if good performance
            if np.mean(eval_returns) > 8000:
                print(f"Saving model with evaluation return {np.mean(eval_returns):.1f}")
                sac.save(args.model_path)
    
    # Final save
    sac.save(args.model_path)
    print(f"Training completed. Model saved to {args.model_path}")


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)

    # Create the environment
    main_env = npfl139.EvaluationEnv(gym.make(main_args.env), main_args.seed, main_args.render_each)

    main(main_env, main_args)