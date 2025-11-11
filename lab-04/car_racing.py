import argparse
import collections
import os

import gymnasium as gym
import numpy as np
import torch

import npfl139
npfl139.require_version("2425.4")

parser = argparse.ArgumentParser()
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=0, type=int, help="Maximum number of threads to use.")

parser.add_argument("--batch_size", default=64, type=int, help="Batch size.")
parser.add_argument("--epsilon", default=0.5, type=float, help="Exploration factor.")
parser.add_argument("--epsilon_final", default=0.01, type=float, help="Final exploration factor.")
parser.add_argument("--epsilon_final_at", default=150, type=int, help="Training episodes.")
parser.add_argument("--gamma", default=0.99, type=float, help="Discounting factor.")
parser.add_argument("--learning_rate", default=0.001, type=float, help="Learning rate.")
parser.add_argument("--target_update_freq", default=10, type=int, help="Target update frequency.")
parser.add_argument("--model_path", default="dqn_model.pth", type=str, help="Path to save/load model.")
parser.add_argument("--continuous", default=0, type=int, help="Use continuous actions.")
parser.add_argument("--frame_skip", default=4, type=int, help="Frame skip.")


class Network:
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    def __init__(self, env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
        h, w, c = env.observation_space.shape
        self._model = torch.nn.Sequential(
            # Conv Block 1
            torch.nn.Conv2d(c, 16, kernel_size=3, stride=2, padding=1),  
            torch.nn.ReLU(),

            # Conv Block 2
            torch.nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  
            torch.nn.ReLU(),
            
            # Conv Block 3
            torch.nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  
            torch.nn.ReLU(),

            # Global Pooling
            torch.nn.AdaptiveAvgPool2d(1),  
            torch.nn.Flatten(),             

            # Fully Connected Head
            torch.nn.Linear(64, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, env.action_space.n)
        ).to(self.device)
        
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=args.learning_rate)
        self._loss = torch.nn.MSELoss()

    def save(self, path: str):
        torch.save(self._model.state_dict(), path)

    def load(self, path: str):
        self._model.load_state_dict(torch.load(path, map_location=self.device))

    @npfl139.typed_torch_function(device, torch.float32, torch.float32)
    def train(self, states: torch.Tensor, q_values: torch.Tensor) -> None:
        self._model.train()
        states = states.permute(0, 3, 1, 2) / 255
        predictions = self._model(states)
        loss = self._loss(predictions, q_values)
        self._optimizer.zero_grad()
        loss.backward()
        with torch.no_grad():
            self._optimizer.step()

    @npfl139.typed_torch_function(device, torch.float32)
    def predict(self, states: torch.Tensor) -> np.ndarray:
        states = states.permute(0, 3, 1, 2) / 255
        self._model.eval()
        with torch.no_grad():
            return self._model(states)

    def copy_weights_from(self, other: "Network") -> None:
        self._model.load_state_dict(other._model.state_dict())


def main(env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
    npfl139.startup(args.seed, args.threads)
    npfl139.global_keras_initializers()

    network = Network(env, args)
    target_network = Network(env, args)
    target_network.copy_weights_from(network)

    if args.recodex:
        network.load(args.model_path)
        while True:
            state, done = env.reset(start_evaluation=True)[0], False
            while not done:
                q_values = network.predict(state[np.newaxis])[0]
                action = np.argmax(q_values)
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
        return

    replay_buffer = npfl139.ReplayBuffer(5000)
    Transition = collections.namedtuple("Transition", ["state", "action", "reward", "done", "next_state"])

    epsilon = args.epsilon
    ep_steps = 0
    while env.episode < args.epsilon_final_at + 25:
        state, done = env.reset()[0], False
        while not done:
            if np.random.uniform() < epsilon:
                action = np.random.randint(env.action_space.n)
            else:
                q_values = network.predict(state[np.newaxis])[0]
                action = np.argmax(q_values)

            next_state, reward, terminated, truncated, _ = env.step(action)
            ep_steps += 1
            done = terminated or truncated

            replay_buffer.append(Transition(state, action, reward, done, next_state))
            state = next_state

            if len(replay_buffer) >= args.batch_size * 5:
                batch = replay_buffer.sample(args.batch_size)
                states = np.array([t.state for t in batch])
                actions = np.array([t.action for t in batch])
                rewards = np.array([t.reward for t in batch])
                dones = np.array([t.done for t in batch])
                next_states = np.array([t.next_state for t in batch])

                # Compute Q-values from the main network for the current states
                q_targets = network.predict(states)

                # Compute Q-values for next states using target network
                q_next = target_network.predict(next_states)

                for i in range(args.batch_size):
                    target = rewards[i]
                    if not dones[i]:
                        target += args.gamma * np.max(q_next[i])
                    q_targets[i, actions[i]] = target

                network.train(states, q_targets)

        if env.episode % args.target_update_freq == 0:
            target_network.copy_weights_from(network)

        epsilon = np.interp(env.episode + 1, [0, args.epsilon_final_at], [args.epsilon, args.epsilon_final])

    network.save(args.model_path)
    

if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)

    # Create the environment
    main_env = npfl139.EvaluationEnv(
        gym.make("CarRacingFS-v3", frame_skip=main_args.frame_skip, continuous=main_args.continuous),
        main_args.seed, main_args.render_each, evaluate_for=15, report_each=1)

    main(main_env, main_args)
