#!/usr/bin/env python3
import argparse
import collections
import random

import gymnasium as gym
import numpy as np
import torch

import npfl139
npfl139.require_version("2425.7")

# Argument parser
parser = argparse.ArgumentParser()
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=0, type=int, help="Maximum number of threads to use.")

# Training hyperparameters
parser.add_argument("--episodes", default=1000, type=int, help="Number of training episodes.")
parser.add_argument("--batch_size", default=32, type=int, help="Batch size.")
parser.add_argument("--gamma", default=0.99, type=float, help="Discount factor.")
parser.add_argument("--epsilon_start", default=0.5, type=float, help="Starting value of epsilon.")
parser.add_argument("--epsilon_end", default=0.01, type=float, help="Minimum value of epsilon.")
parser.add_argument("--epsilon_final_at", default=750, type=int, help="Training episodes.")
parser.add_argument("--learning_rate", default=0.001, type=float, help="Learning rate.")
parser.add_argument("--target_update_episodes", default=10, type=int, help="How often to update target network in episodes.")
parser.add_argument("--buffer_size", default=10000, type=int, help="Replay buffer capacity.")

class Network:
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    def __init__(self, env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
        h, w, c = env.observation_space.shape

        self._model = torch.nn.Sequential(
            # Input: [B, C, H, W]
            torch.nn.Conv2d(c, 32, kernel_size=3, stride=2, padding=1),  
            torch.nn.ReLU(),

            # Conv Block 2
            torch.nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  
            torch.nn.ReLU(),
            
            # Conv Block 3
            torch.nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  
            torch.nn.ReLU(),

            torch.nn.AdaptiveAvgPool2d(1),  # [B, 128, 1, 1]
            torch.nn.Flatten(),  # [B, 128]

            torch.nn.Linear(64, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, env.action_space.n)
        ).to(self.device)

        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=args.learning_rate)
        self._scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self._optimizer, T_max=args.episodes)
        self._loss = torch.nn.SmoothL1Loss()

    def save(self, path: str):
        torch.save(self._model.state_dict(), path)

    def load(self, path: str):
        self._model.load_state_dict(torch.load(path, map_location=self.device))

    def train(self, states: torch.Tensor, q_values: torch.Tensor) -> None:
        self._model.train()
        states = states.permute(0, 3, 1, 2).to(self.device) / 255.0
        q_values = q_values.to(self.device)
        predictions = self._model(states)
        loss = self._loss(predictions, q_values)
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()
        self._scheduler.step()

    def predict(self, states: np.ndarray) -> np.ndarray:
        self._model.eval()
        with torch.no_grad():
            states_tensor = torch.tensor(states, dtype=torch.float32).permute(0, 3, 1, 2).to(self.device) / 255.0
            return self._model(states_tensor).cpu().numpy()

    def copy_weights_from(self, other: "Network") -> None:
        self._model.load_state_dict(other._model.state_dict())


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, experience):
        self.buffer.append(experience)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones),
        )

    def __len__(self):
        return len(self.buffer)


def main(env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
    npfl139.startup(args.seed, args.threads)
    npfl139.global_keras_initializers()

    model = Network(env, args)
    target_model = Network(env, args)
    target_model.copy_weights_from(model)


    if args.recodex:
        model.load("model.pth")
        while True:
            state, done = env.reset(options={"start_evaluation": True})[0], False
            while not done:
                q_values = model.predict(state[np.newaxis])[0]
                action = int(np.argmax(q_values))
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
        return


    buffer = ReplayBuffer(capacity=args.buffer_size)
    epsilon = args.epsilon_start
    returns = []

    for episode in range(args.episodes):
        state, done = env.reset()[0], False
        episode_reward = 0

        while not done:
            if args.render_each and episode % args.render_each == 0:
                env.render()

            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                q_values = model.predict(state[np.newaxis])[0]
                action = int(np.argmax(q_values))

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            buffer.add((state, action, reward, next_state, done))
            state = next_state
            episode_reward += reward

            if len(buffer) >= args.batch_size:
                states, actions, rewards, next_states, dones = buffer.sample(args.batch_size)

                q_targets = model.predict(states)
                q_next = target_model.predict(next_states)

                for i in range(args.batch_size):
                    target = rewards[i]
                    if not dones[i]:
                        target += args.gamma * np.max(q_next[i])
                    q_targets[i, actions[i]] = target

                model.train(torch.tensor(states, dtype=torch.float32), torch.tensor(q_targets, dtype=torch.float32))

        # Epsilon decay
        if args.epsilon_final_at:
            epsilon = np.interp(episode + 1, [0, args.epsilon_final_at], [args.epsilon_start, args.epsilon_end])
        
        # print(len(buffer), model._scheduler.get_last_lr()[0], epsilon)

        returns.append(episode_reward)
        if len(returns) > 100:
            returns.pop(0)

        if (episode + 1) % args.target_update_episodes == 0:
            target_model.copy_weights_from(model)

    model.save("model.pth")


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)

    main_env = npfl139.EvaluationEnv(
        gym.make("CartPolePixels-v1"),
        main_args.seed,
        main_args.render_each
    )

    main(main_env, main_args)
