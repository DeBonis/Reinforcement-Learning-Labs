#!/usr/bin/env python3
import argparse
import collections
import copy

import gymnasium as gym
import numpy as np
import torch

import npfl139
npfl139.require_version("2425.8")

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--env", default="BipedalWalker-v3", type=str, help="Environment.")
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")
parser.add_argument("--seed", default=None, type=int, help="Random seed.")
parser.add_argument("--threads", default=0, type=int, help="Maximum number of threads to use.")
# For these and any other arguments you add, ReCodEx will keep your default value.
parser.add_argument("--batch_size", default=64, type=int, help="Batch size.")
parser.add_argument("--envs", default=16, type=int, help="Environments.")
parser.add_argument("--evaluate_each", default=100, type=int, help="Evaluate each number of updates.")
parser.add_argument("--evaluate_for", default=100, type=int, help="Evaluate the given number of episodes.")
parser.add_argument("--gamma", default=0.99, type=float, help="Discounting factor.")
parser.add_argument("--hidden_layer_size", default=256, type=int, help="Size of hidden layer.")
parser.add_argument("--learning_rate", default=0.001, type=float, help="Learning rate.")
parser.add_argument("--replay_buffer_size", default=500_000, type=int, help="Replay buffer size")
parser.add_argument("--target_entropy", default=-4, type=float, help="Target entropy per action component.")
parser.add_argument("--target_tau", default=0.01, type=float, help="Target network update weight.")
parser.add_argument("--model_path", default="walker.pt", type=str, help="Model path")


class Agent:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(self, env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
        self.args = args
        self.env = env

        class Actor(torch.nn.Module):
            def __init__(self, hidden_layer_size: int, args: argparse.Namespace):
                super().__init__()
                self.hidden1 = torch.nn.Linear(np.prod(env.observation_space.shape), hidden_layer_size)
                self.hidden2 = torch.nn.Linear(hidden_layer_size, hidden_layer_size)
                self.mu = torch.nn.Linear(hidden_layer_size, np.prod(env.action_space.shape))
                self.log_std = torch.nn.Linear(hidden_layer_size, np.prod(env.action_space.shape))

                self.register_buffer("action_scale", torch.tensor((env.action_space.high - env.action_space.low) / 2, dtype=torch.float32))
                self.register_buffer("action_offset", torch.tensor((env.action_space.high + env.action_space.low) / 2, dtype=torch.float32))

                self._transform = torch.distributions.transforms.ComposeTransform([
                    torch.distributions.transforms.TanhTransform(cache_size=1),
                    torch.distributions.transforms.AffineTransform(self.action_offset, self.action_scale)
                ], cache_size=1)

                self.log_alpha = torch.nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
                self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=args.learning_rate)
                self.target_entropy = args.target_entropy * np.prod(env.action_space.shape)  # scale with action dim

            def forward(self, inputs: torch.Tensor, sample: bool):
                x = torch.relu(self.hidden1(inputs))
                x = torch.relu(self.hidden2(x))

                mus = self.mu(x)
                log_sds = self.log_std(x)
                sds = torch.exp(log_sds).clamp(min=1e-6)

                distribution = torch.distributions.Normal(mus, sds)
                transformed_distribution = torch.distributions.TransformedDistribution(distribution, self._transform)

                if sample:
                    actions = transformed_distribution.rsample()
                    log_prob = transformed_distribution.log_prob(actions).sum(dim=-1)  # notice sum, not mean
                else:
                    actions = torch.tanh(mus) * self.action_scale + self.action_offset
                    log_prob = None

                return actions, log_prob, self.log_alpha.exp()

        self._actor = Actor(args.hidden_layer_size, args).to(self.device)

        class Critic(torch.nn.Module):
            def __init__(self, hidden_layer_size: int):
                super().__init__()
                self.fc1 = torch.nn.Linear(np.prod(env.observation_space.shape) + np.prod(env.action_space.shape), hidden_layer_size)
                self.fc2 = torch.nn.Linear(hidden_layer_size, hidden_layer_size)
                self.out = torch.nn.Linear(hidden_layer_size, 1)

            def forward(self, states: torch.Tensor, actions: torch.Tensor):
                x = torch.cat([states, actions], dim=-1)
                x = torch.relu(self.fc1(x))
                x = torch.relu(self.fc2(x))
                return self.out(x)

        self._critic1 = Critic(args.hidden_layer_size).to(self.device)
        self._critic2 = Critic(args.hidden_layer_size).to(self.device)
        self._target_critic1 = copy.deepcopy(self._critic1).to(self.device)
        self._target_critic2 = copy.deepcopy(self._critic2).to(self.device)

        self._actor_optimizer = torch.optim.Adam(self._actor.parameters(), lr=args.learning_rate)
        self._critic_optimizer = torch.optim.Adam(
            list(self._critic1.parameters()) + list(self._critic2.parameters()), lr=args.learning_rate
        )

        self._mse_loss = torch.nn.MSELoss()

    @npfl139.typed_torch_function(device, torch.float32, torch.float32, torch.float32)
    def train(self, states: torch.Tensor, actions: torch.Tensor, returns: torch.Tensor) -> tuple[float, float]:
        sampled_actions, log_probs, alpha = self._actor(states, sample=True)

        q1_pred = self._critic1(states, sampled_actions)
        q2_pred = self._critic2(states, sampled_actions)
        q_pred = torch.min(q1_pred, q2_pred)

        actor_loss = (alpha.detach() * log_probs - q_pred).mean()

        q1_real = self._critic1(states, actions)
        q2_real = self._critic2(states, actions)

        critic_loss = self._mse_loss(q1_real, returns.unsqueeze(-1)) + self._mse_loss(q2_real, returns.unsqueeze(-1))

        # Optimize actor
        self._actor_optimizer.zero_grad()
        actor_loss.backward(retain_graph=True)  # Retain graph since alpha needs same backward
        self._actor_optimizer.step()

        # Optimize critics
        self._critic_optimizer.zero_grad()
        critic_loss.backward()
        self._critic_optimizer.step()

        # Alpha loss
        alpha_loss = -(self._actor.log_alpha * (log_probs.detach() + self._actor.target_entropy)).mean()

        self._actor.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self._actor.alpha_optimizer.step()

        npfl139.update_params_by_ema(self._target_critic1, self._critic1, self.args.target_tau)
        npfl139.update_params_by_ema(self._target_critic2, self._critic2, self.args.target_tau)

        # Return losses for logging
        return actor_loss.item(), critic_loss.item(), self._actor.log_alpha.item()

    @npfl139.typed_torch_function(device, torch.float32)
    def predict_mean_actions(self, states: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return self._actor(states, sample=False)[0]

    @npfl139.typed_torch_function(device, torch.float32)
    def predict_sampled_actions(self, states: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return self._actor(states, sample=True)[0]

    @npfl139.typed_torch_function(device, torch.float32)
    def predict_values(self, states: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            sampled_actions, log_probs, alpha = self._actor(states, sample=True)
            q1 = self._target_critic1(states, sampled_actions)
            q2 = self._target_critic2(states, sampled_actions)
            q = torch.min(q1, q2)
            values = q - alpha * log_probs.unsqueeze(-1)
            return values.squeeze(-1)

    def save_actor(self, path: str) -> None:
        torch.save(self._actor.state_dict(), path)

    def load_actor(self, path: str) -> None:
        self._actor.load_state_dict(torch.load(path, map_location=self.device))


def main(env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
    npfl139.startup(args.seed, args.threads)
    npfl139.global_keras_initializers()

    agent = Agent(env, args)

    def evaluate_episode(start_evaluation: bool = False, logging: bool = True) -> float:
        state = env.reset(options={"start_evaluation": start_evaluation, "logging": logging})[0]
        rewards, done = 0, False
        while not done:
            action = agent.predict_mean_actions(state)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            rewards += reward
        return rewards

    if args.recodex:
        agent.load_actor(args.model_path)
        while True:
            evaluate_episode(True)

    vector_env = gym.make_vec(args.env, args.envs, gym.VectorizeMode.ASYNC,
                              vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP})

    replay_buffer = npfl139.MonolithicReplayBuffer(args.replay_buffer_size, args.seed)
    Transition = collections.namedtuple("Transition", ["state", "action", "reward", "done", "next_state"])

    state = vector_env.reset(seed=args.seed)[0]
    steps = 0
    best_return = 0
    while True:
        for _ in range(args.evaluate_each):
            action = agent.predict_sampled_actions(state)
            next_state, reward, terminated, truncated, _ = vector_env.step(action)
            done = terminated | truncated
            reward = np.where(done & (reward < 0), 0.0, reward)
            reward += 0.01
            replay_buffer.append_batch(Transition(state, action, reward, done, next_state))
            state = next_state

            if len(replay_buffer) >= args.batch_size:
                states, actions, rewards, dones, next_states = replay_buffer.sample(args.batch_size)
                returns = rewards + args.gamma * (1.0 - dones) * agent.predict_values(next_states)
                actor_loss, critic_loss, log_alpha = agent.train(states, actions, returns)
                if steps % args.evaluate_each == 0:
                    print(f"Train step {steps}: Actor Loss: {actor_loss:.3f}, Critic Loss: {critic_loss:.3f}, Alpha: {log_alpha:.3f}")
                steps += 1

        returns = [evaluate_episode() for _ in range(args.evaluate_for)]
        avg_return = np.mean(returns)
        print(f"Evaluation average return: {avg_return}")
        if avg_return >= best_return:
            best_return = avg_return
            agent.save_actor(args.model_path)
            break

    while True:
        evaluate_episode(start_evaluation=True)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main_env = npfl139.EvaluationEnv(gym.make(main_args.env), main_args.seed, main_args.render_each)
    main(main_env, main_args)
