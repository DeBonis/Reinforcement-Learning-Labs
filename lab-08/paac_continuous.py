#!/usr/bin/env python3
import argparse

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

import npfl139
npfl139.require_version("2425.8")

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")
parser.add_argument("--seed", default=None, type=int, help="Random seed.")
parser.add_argument("--threads", default=0, type=int, help="Maximum number of threads to use.")
# For these and any other arguments you add, ReCodEx will keep your default value.
parser.add_argument("--entropy_regularization", default=0.01, type=float, help="Entropy regularization weight.")
parser.add_argument("--envs", default=16, type=int, help="Number of parallel environments.")
parser.add_argument("--evaluate_each", default=100, type=int, help="Evaluate each number of batches.")
parser.add_argument("--evaluate_for", default=10, type=int, help="Evaluate the given number of episodes.")
parser.add_argument("--gamma", default=0.99, type=float, help="Discounting factor.")
parser.add_argument("--hidden_layer_size", default=128, type=int, help="Size of hidden layer.")
parser.add_argument("--learning_rate", default=0.002, type=float, help="Learning rate.")
parser.add_argument("--tiles", default=64, type=int, help="Tiles to use.")


class Agent:
    # Use GPU if available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(self, env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
        # TODO: Create embedding for tile-coded input.
        self.embedding = torch.nn.EmbeddingBag(num_embeddings=env.observation_space.nvec.max(), embedding_dim=args.hidden_layer_size, mode="sum")

        # TODO: Create actor networks for mus and sds.
        self.actor_mu = torch.nn.Sequential(
            torch.nn.Linear(args.hidden_layer_size, args.hidden_layer_size),
            torch.nn.ReLU(),
            torch.nn.Linear(args.hidden_layer_size, env.action_space.shape[0]),
            torch.nn.Tanh()
        )

        self.actor_sd = torch.nn.Sequential(
            torch.nn.Linear(args.hidden_layer_size, args.hidden_layer_size),
            torch.nn.ReLU(),
            torch.nn.Linear(args.hidden_layer_size, env.action_space.shape[0]),
            torch.nn.Softplus()
        )

        # TODO: Create critic network.
        self.critic = torch.nn.Sequential(
            torch.nn.Linear(args.hidden_layer_size, args.hidden_layer_size),
            torch.nn.ReLU(),
            torch.nn.Linear(args.hidden_layer_size, 1)
        )

        self.actor_optimizer = torch.optim.Adam(list(self.actor_mu.parameters()) + list(self.actor_sd.parameters()), lr=args.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.learning_rate)
        self.critic_loss = torch.nn.MSELoss()
        self.args = args

    @npfl139.typed_torch_function(device, torch.int64, torch.float32, torch.float32)
    def train(self, states: torch.Tensor, actions: torch.Tensor, returns: torch.Tensor) -> None:
        # TODO: Run the model on given `states` and compute `sds`, `mus` and predicted values.
        embedded = self.embedding(states)
        mus = self.actor_mu(embedded)
        sds = self.actor_sd(embedded)

        # Avoid NaNs by ensuring sds are strictly positive and finite
        sds = torch.clamp(sds, min=1e-4, max=1e2)

        dist = torch.distributions.Normal(mus, sds)
        log_probs = dist.log_prob(actions).sum(dim=1)

        # Detach values only for advantage calculation, not for critic
        values = self.critic(embedded).squeeze(1)
        advantages = returns - values.detach()

        # TODO: Actor loss = REINFORCE + entropy regularization
        actor_loss = -(log_probs * advantages).mean()
        if self.args.entropy_regularization:
            entropy = dist.entropy().sum(dim=1).mean()
            actor_loss -= self.args.entropy_regularization * entropy

        self.actor_optimizer.zero_grad()
        actor_loss.backward(retain_graph=True)
        self.actor_optimizer.step()

        # TODO: Train the critic using MSE
        critic_loss = self.critic_loss(values, returns)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

    @npfl139.typed_torch_function(device, torch.int64)
    def predict_actions(self, states: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        # TODO: Return predicted action distributions (mus and sds).
        embedded = self.embedding(states)
        mus = self.actor_mu(embedded)
        sds = self.actor_sd(embedded)
        sds = torch.clamp(sds, min=1e-4, max=1e2)
        return mus.detach().cpu().numpy(), sds.detach().cpu().numpy()

    @npfl139.typed_torch_function(device, torch.int64)
    def predict_values(self, states: torch.Tensor) -> np.ndarray:
        # TODO: Return predicted state-action values.
        embedded = self.embedding(states)
        values = self.critic(embedded).squeeze(1)
        return values.detach().cpu().numpy()


def main(env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
    npfl139.startup(args.seed, args.threads)
    npfl139.global_keras_initializers()
    agent = Agent(env, args)

    def evaluate_episode(start_evaluation: bool = False, logging: bool = True) -> float:
        state = env.reset(options={"start_evaluation": start_evaluation, "logging": logging})[0]
        rewards, done = 0, False
        while not done:
            # TODO: Predict an action using the greedy policy.
            mu, _ = agent.predict_actions(np.array([state]))
            action = np.clip(mu[0], env.action_space.low, env.action_space.high)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            rewards += reward
        return rewards

    vector_env = gym.make_vec("MountainCarContinuous-v0", args.envs, gym.VectorizeMode.ASYNC,
                              wrappers=[lambda env: npfl139.DiscreteMountainCarWrapper(env, tiles=args.tiles)],
                              vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP})
    states = vector_env.reset(seed=args.seed)[0]

    training = True
    while training:
        for _ in range(args.evaluate_each):
            # TODO: Sample actions from predicted distributions.
            mus, sds = agent.predict_actions(states)
            actions = np.random.normal(mus, sds)
            actions = np.clip(actions, vector_env.single_action_space.low, vector_env.single_action_space.high)

            next_states, rewards, terminated, truncated, _ = vector_env.step(actions)
            dones = terminated | truncated

            # TODO(paac): Compute estimates of returns by one-step bootstrapping
            next_values = agent.predict_values(next_states)
            returns = rewards + args.gamma * next_values * (~dones)

            # TODO(paac): Train agent
            agent.train(states, actions, returns)

            states = next_states

        returns = [evaluate_episode() for _ in range(args.evaluate_for)]
        if np.mean(returns) >= 90:
            training = False

    while True:
        evaluate_episode(start_evaluation=True)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main_env = npfl139.EvaluationEnv(
        npfl139.DiscreteMountainCarWrapper(gym.make("MountainCarContinuous-v0"), tiles=main_args.tiles),
        main_args.seed, main_args.render_each)
    main(main_env, main_args)
