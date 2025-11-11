#!/usr/bin/env python3
import argparse
import os

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import npfl139
npfl139.require_version("2425.10")

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--env", default="SingleCollect-v0", type=str, help="Environment.")
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")
parser.add_argument("--seed", default=None, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# For these and any other arguments you add, ReCodEx will keep your default value.
parser.add_argument("--batch_size", default=64, type=int, help="Batch size.")
parser.add_argument("--clip_epsilon", default=0.2, type=float, help="Clipping epsilon.")
parser.add_argument("--entropy_regularization", default=0.005, type=float, help="Entropy regularization weight.")
parser.add_argument("--envs", default=16, type=int, help="Workers during experience collection.")
parser.add_argument("--epochs", default=5, type=int, help="Epochs to train each iteration.")
parser.add_argument("--evaluate_each", default=50, type=int, help="Evaluate each given number of iterations.")
parser.add_argument("--evaluate_for", default=100, type=int, help="Evaluate the given number of episodes.")
parser.add_argument("--gamma", default=0.99, type=float, help="Discounting factor.")
parser.add_argument("--hidden_layer_size", default=128, type=int, help="Size of hidden layer.")
parser.add_argument("--learning_rate", default=0.0005, type=float, help="Learning rate.")
parser.add_argument("--trace_lambda", default=0.95, type=float, help="Traces factor lambda.")
parser.add_argument("--worker_steps", default=256, type=int, help="Steps for each worker to perform.")


class Agent:
    # Use GPU if available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(self, env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
        self._args = args

        # Create actor network (policy)
        self._actor = nn.Sequential(
            nn.Linear(env.observation_space.shape[0], args.hidden_layer_size),
            nn.ReLU(),
            nn.Linear(args.hidden_layer_size, args.hidden_layer_size),
            nn.ReLU(),
            nn.Linear(args.hidden_layer_size, env.action_space.n),
            nn.Softmax(dim=-1)
        ).to(self.device)
        
        # Create critic network (value function)
        self._critic = nn.Sequential(
            nn.Linear(env.observation_space.shape[0], args.hidden_layer_size),
            nn.ReLU(),
            nn.Linear(args.hidden_layer_size, args.hidden_layer_size),
            nn.ReLU(),
            nn.Linear(args.hidden_layer_size, 1)
        ).to(self.device)
        
        # Create optimizers for both networks
        self._actor_optimizer = optim.Adam(self._actor.parameters(), lr=args.learning_rate)
        self._critic_optimizer = optim.Adam(self._critic.parameters(), lr=args.learning_rate)

    # The `npfl139.typed_torch_function` automatically converts input arguments
    # to PyTorch tensors of given type, and converts the result to a NumPy array.
    @npfl139.typed_torch_function(device, torch.float32, torch.int64, torch.float32, torch.float32, torch.float32)
    def train(self, states: torch.Tensor, actions: torch.Tensor, action_probs: torch.Tensor,
              advantages: torch.Tensor, returns: torch.Tensor) -> None:
        # Reset gradients
        self._actor_optimizer.zero_grad()
        self._critic_optimizer.zero_grad()
        
        # Get current action probabilities
        current_probs = self._actor(states)
        
        # Extract probability of selected actions
        dist = torch.distributions.Categorical(current_probs)
        new_action_probs = dist.probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Calculate the probability ratio
        ratio = new_action_probs / action_probs
        
        # Calculate the PPO loss with clipping
        clip_epsilon = self._args.clip_epsilon
        clipped_ratio = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon)
        surrogate_loss = torch.min(ratio * advantages, clipped_ratio * advantages)
        ppo_loss = -surrogate_loss.mean()
        
        # Calculate entropy bonus for exploration
        entropy = dist.entropy().mean()
        entropy_loss = -self._args.entropy_regularization * entropy
        
        # Complete actor loss
        actor_loss = ppo_loss + entropy_loss
        
        # Calculate critic loss (MSE)
        value_predictions = self._critic(states).squeeze(1)
        critic_loss = torch.nn.functional.mse_loss(value_predictions, returns)
        
        # Perform backpropagation
        actor_loss.backward()
        critic_loss.backward()
        
        # Update parameters
        self._actor_optimizer.step()
        self._critic_optimizer.step()

    @npfl139.typed_torch_function(device, torch.float32)
    def predict_actions(self, states: torch.Tensor) -> np.ndarray:
        # Return predicted action probabilities
        return self._actor(states)

    @npfl139.typed_torch_function(device, torch.float32)
    def predict_values(self, states: torch.Tensor) -> np.ndarray:
        # Return estimates of value function
        return self._critic(states).squeeze(-1)

    # Serialization methods.
    def save_actor(self, path: str) -> None:
        torch.save(self._actor.state_dict(), path)

    def load_actor(self, path: str) -> None:
        self._actor.load_state_dict(torch.load(path, map_location=self.device))


def main(env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
    # Set the random seed and the number of threads.
    npfl139.startup(args.seed, args.threads)
    npfl139.global_keras_initializers()  # Use Keras-style Xavier parameter initialization.

    # Construct the agent.
    agent = Agent(env, args)

    def evaluate_episode(start_evaluation: bool = False, logging: bool = True) -> float:
        state = env.reset(options={"start_evaluation": start_evaluation, "logging": logging})[0]
        rewards, done = 0, False
        while not done:
            # Use greedy policy for evaluation (select the action with highest probability)
            action_probs = agent.predict_actions(np.expand_dims(state, axis=0))[0]
            action = np.argmax(action_probs)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            rewards += reward
        return rewards
    
    agent.load_actor("single_collect_agent.pt")
    # Final evaluation
    while True:
        evaluate_episode(start_evaluation=True)

    # Create an asynchronous vector environment for training.
    vector_env = gym.make_vec(args.env, args.envs, gym.VectorizeMode.ASYNC,
                              vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP})

    # Training
    state = vector_env.reset(seed=args.seed)[0]
    training, iteration = True, 0
    while training: 
        # Collect experience
        states, actions, action_probs, rewards, dones, values = [], [], [], [], [], []
        for _ in range(args.worker_steps):
            # Sample actions from the policy
            current_state = np.array(state, dtype=np.float32)
            current_probs = agent.predict_actions(current_state)
            current_values = agent.predict_values(current_state)
            
            # Sample actions based on the probabilities
            action_distribution = torch.distributions.Categorical(torch.tensor(current_probs))
            action = action_distribution.sample().numpy()
            
            # Get the probabilities of the selected actions
            action_prob = np.array([current_probs[i, action[i]] for i in range(args.envs)])
            
            # Perform the environment interaction
            next_state, reward, terminated, truncated, _ = vector_env.step(action)
            done = terminated | truncated
            
            # Store the collected data
            states.append(current_state)
            actions.append(action)
            action_probs.append(action_prob)
            rewards.append(reward)
            dones.append(done)
            values.append(current_values)
            
            state = next_state

        # Convert lists to numpy arrays
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int64)
        action_probs = np.array(action_probs, dtype=np.float32)
        rewards = np.array(rewards, dtype=np.float32)
        dones = np.array(dones, dtype=np.bool_)
        values = np.array(values, dtype=np.float32)
        
        # Calculate advantages and returns using GAE (Generalized Advantage Estimation)
        advantages = np.zeros((args.worker_steps, args.envs), dtype=np.float32)
        returns = np.zeros((args.worker_steps, args.envs), dtype=np.float32)
        
        # Get the value of the last state to bootstrap from
        last_values = agent.predict_values(state)
        
        # Initialize the next value and next advantage for bootstrapping
        next_value = last_values
        next_advantage = 0
        
        # Calculate advantages and returns (backward)
        for t in reversed(range(args.worker_steps)):
            # If done, use 0 as the next value for bootstrapping
            # Otherwise, use the predicted next value
            masks = 1.0 - dones[t].astype(np.float32)
            
            # Calculate TD-error
            delta = rewards[t] + args.gamma * next_value * masks - values[t]
            
            # Calculate advantage using GAE
            advantages[t] = delta + args.gamma * args.trace_lambda * next_advantage * masks
            
            # Calculate returns
            next_value = values[t]
            next_advantage = advantages[t]
            returns[t] = advantages[t] + values[t]
        
        # Reshape the data
        states = states.reshape(-1, states.shape[-1])
        actions = actions.reshape(-1)
        action_probs = action_probs.reshape(-1)
        advantages = advantages.reshape(-1)
        returns = returns.reshape(-1)
        
        # Normalize advantages for more stable training
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Create dataset and dataloader for batch training
        dataset = TensorDataset(
            torch.tensor(states, dtype=torch.float32),
            torch.tensor(actions, dtype=torch.int64),
            torch.tensor(action_probs, dtype=torch.float32),
            torch.tensor(advantages, dtype=torch.float32),
            torch.tensor(returns, dtype=torch.float32)
        )
        
        # Train for multiple epochs
        for _ in range(args.epochs):
            # Create a new dataloader for each epoch to reshuffle the data
            dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
            
            # Train on mini-batches
            for batch_states, batch_actions, batch_action_probs, batch_advantages, batch_returns in dataloader:
                agent.train(batch_states, batch_actions, batch_action_probs, batch_advantages, batch_returns)

        # Periodic evaluation
        iteration += 1
        if iteration % args.evaluate_each == 0:
            returns = [evaluate_episode() for _ in range(args.evaluate_for)]
            mean_return = np.mean(returns)
            print(f"Iteration {iteration}, mean return: {mean_return:.2f}")
            
            # Check if the environment is solved
            if mean_return >= 500:
                print(f"Environment solved in {iteration} iterations!")
                # Save the model
                agent.save_actor("single_collect_agent.pt")
                training = False


    agent.load_actor("single_collect_agent.pt")
    # Final evaluation
    while True:
        evaluate_episode(start_evaluation=True)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)

    # Create the environment
    main_env = npfl139.EvaluationEnv(gym.make(main_args.env), main_args.seed, main_args.render_each)

    main(main_env, main_args)