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
npfl139.require_version("2425.13")

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--agents", default=2, type=int, help="Agents to use.")
parser.add_argument("--recodex", default=True, action="store_true", help="Running in ReCodEx")
parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")
parser.add_argument("--seed", default=None, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# For these and any other arguments you add, ReCodEx will keep your default value.
parser.add_argument("--batch_size", default=256, type=int, help="Batch size.")
parser.add_argument("--clip_epsilon", default=0.1, type=float, help="Clipping epsilon.")
parser.add_argument("--entropy_regularization", default=0.01, type=float, help="Entropy regularization weight.")
parser.add_argument("--envs", default=32, type=int, help="Workers during experience collection.")
parser.add_argument("--epochs", default=4, type=int, help="Epochs to train each iteration.")
parser.add_argument("--evaluate_each", default=25, type=int, help="Evaluate each given number of iterations.")
parser.add_argument("--evaluate_for", default=100, type=int, help="Evaluate the given number of episodes.")
parser.add_argument("--gamma", default=0.99, type=float, help="Discounting factor.")
parser.add_argument("--hidden_layer_size", default=256, type=int, help="Size of hidden layer.")
parser.add_argument("--learning_rate", default=3e-4, type=float, help="Learning rate.")
parser.add_argument("--trace_lambda", default=0.95, type=float, help="Traces factor lambda.")
parser.add_argument("--worker_steps", default=128, type=int, help="Steps for each worker to perform.")


class Agent:
    # Use GPU if available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(self, observation_space: gym.Space, action_space: gym.Space, args: argparse.Namespace) -> None:
        self._args = args

        # Create an actor using a single hidden layer with `args.hidden_layer_size`
        # units and ReLU activation, produce a policy with `action_space.n` discrete actions.
        self._actor = nn.Sequential(
            nn.Linear(observation_space.shape[0], args.hidden_layer_size),
            nn.ReLU(),
            nn.Linear(args.hidden_layer_size, args.hidden_layer_size),
            nn.ReLU(),
            nn.Linear(args.hidden_layer_size, action_space.n)
        ).to(self.device)

        # Create a critic (value predictor) consisting of a single hidden layer with
        # `args.hidden_layer_size` units and ReLU activation, and and output layer with a single output.
        self._critic = nn.Sequential(
            nn.Linear(observation_space.shape[0], args.hidden_layer_size),
            nn.ReLU(),
            nn.Linear(args.hidden_layer_size, args.hidden_layer_size),
            nn.ReLU(),
            nn.Linear(args.hidden_layer_size, 1)
        ).to(self.device)
        
        # Create optimizers for both networks
        self._actor_optimizer = optim.Adam(self._actor.parameters(), lr=args.learning_rate, eps=1e-5)
        self._critic_optimizer = optim.Adam(self._critic.parameters(), lr=args.learning_rate, eps=1e-5)

    # The `npfl139.typed_torch_function` automatically converts input arguments
    # to PyTorch tensors of given type, and converts the result to a NumPy array.
    @npfl139.typed_torch_function(device, torch.float32, torch.int64, torch.float32, torch.float32, torch.float32)
    def train(self, states: torch.Tensor, actions: torch.Tensor, action_probs: torch.Tensor,
              advantages: torch.Tensor, returns: torch.Tensor) -> None:
        # Perform a single training step of the PPO algorithm.
        # Reset gradients
        self._actor_optimizer.zero_grad()
        self._critic_optimizer.zero_grad()
        
        # Get current action logits
        logits = self._actor(states)
        
        # Create distribution from logits
        dist = torch.distributions.Categorical(logits=logits)
        
        # Get log probabilities of selected actions
        log_probs = dist.log_prob(actions)
        old_log_probs = torch.log(action_probs + 1e-10)
        
        # Calculate the probability ratio
        ratio = torch.exp(log_probs - old_log_probs)
        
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
        
        # The critic model is trained in a standard way, by using the MSE
        # error between the predicted value function and target returns.
        value_predictions = self._critic(states).squeeze(1)
        critic_loss = torch.nn.functional.mse_loss(value_predictions, returns)
        
        # Perform backpropagation
        actor_loss.backward()
        critic_loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self._actor.parameters(), 0.5)
        torch.nn.utils.clip_grad_norm_(self._critic.parameters(), 0.5)
        
        # Update parameters
        self._actor_optimizer.step()
        self._critic_optimizer.step()

    @npfl139.typed_torch_function(device, torch.float32)
    def predict_actions(self, states: torch.Tensor) -> np.ndarray:
        # Return predicted action probabilities.
        logits = self._actor(states)
        return torch.softmax(logits, dim=-1)

    @npfl139.typed_torch_function(device, torch.float32)
    def predict_values(self, states: torch.Tensor) -> np.ndarray:
        # Return estimates of value function.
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

    # Construct the agents, each for the same observation space and corresponding action space.
    agents = [Agent(env.observation_space, env.action_space[i], args) for i in range(args.agents)]

    def evaluate_episode(start_evaluation: bool = False, logging: bool = True) -> float:
        state = env.reset(options={"start_evaluation": start_evaluation, "logging": logging})[0]
        rewards, done = 0, False
        while not done:
            # Predict a vector of actions using the greedy policy.
            action = []
            for i in range(args.agents):
                # Get action probabilities for agent i
                action_probs = agents[i].predict_actions(np.expand_dims(state, axis=0))[0]
                # Select action with highest probability (greedy)
                action.append(np.argmax(action_probs))
            
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            rewards += reward
        return rewards

    # Try to load existing models
    models_exist = True
    for i in range(args.agents):
        if not os.path.exists(f"multi_collect_agent_{i}.pt"):
            models_exist = False
            break
    
    # If models exist and we're in ReCodEx, just do evaluation
    if models_exist and args.recodex:
        print("Loading existing models for evaluation...")
        for i in range(args.agents):
            agents[i].load_actor(f"multi_collect_agent_{i}.pt")
        
        # Final evaluation
        while True:
            evaluate_episode(start_evaluation=True)
        return

    # Create an asynchronous vector environment for training.
    vector_env = gym.make_vec(env.spec.id, args.envs, gym.VectorizeMode.ASYNC, agents=args.agents,
                              vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP})

    # Training
    state = vector_env.reset(seed=args.seed)[0]
    training, iteration = True, 0
    while training:
        # Collect experience. Notably, we collect the following quantities
        # as tensors with the first two dimensions `[args.worker_steps, args.envs]`,
        # and the third dimension being `args.agents` for `action*`, `rewards`, `values`.
        states, actions, action_probs, rewards, dones, values = [], [], [], [], [], []
        for _ in range(args.worker_steps):
            # Choose `action` with shape `[args.envs, args.agents]`. For each agent,
            # the actions should be sampled from the policies generated by the `predict_actions`
            # of the corresponding network executed on `state`, a tensor of `args.envs` states.
            current_state = np.array(state, dtype=np.float32)
            
            # Get actions and values for all agents
            agent_actions = []
            agent_action_probs = []
            agent_values = []
            
            for i in range(args.agents):
                # Get action probabilities for agent i
                probs = agents[i].predict_actions(current_state)
                vals = agents[i].predict_values(current_state)
                
                # Sample actions based on the probabilities
                action_distribution = torch.distributions.Categorical(torch.tensor(probs))
                sampled_actions = action_distribution.sample().numpy()
                
                # Get the probabilities of the selected actions
                selected_probs = np.array([probs[j, sampled_actions[j]] for j in range(args.envs)])
                
                agent_actions.append(sampled_actions)
                agent_action_probs.append(selected_probs)
                agent_values.append(vals)
            
            # Stack actions to shape [args.envs, args.agents]
            action = np.stack(agent_actions, axis=1)
            action_prob = np.stack(agent_action_probs, axis=1)
            value = np.stack(agent_values, axis=1)

            # Perform the step, extracting the per-agent rewards for training
            next_state, _, terminated, truncated, info = vector_env.step(action)
            reward = np.array([*info["agent_rewards"]])
            done = terminated | truncated

            # Compute and collect the required quantities.
            states.append(current_state)
            actions.append(action)
            action_probs.append(action_prob)
            rewards.append(reward)
            dones.append(done)
            values.append(value)

            state = next_state

        # Convert lists to numpy arrays
        states = np.array(states, dtype=np.float32)  # [worker_steps, envs, obs_dim]
        actions = np.array(actions, dtype=np.int64)  # [worker_steps, envs, agents]
        action_probs = np.array(action_probs, dtype=np.float32)  # [worker_steps, envs, agents]
        rewards = np.array(rewards, dtype=np.float32)  # [worker_steps, envs, agents]
        dones = np.array(dones, dtype=np.bool_)  # [worker_steps, envs]
        values = np.array(values, dtype=np.float32)  # [worker_steps, envs, agents]

        for a in range(args.agents):
            # For the given agent, estimate `advantages` and `returns` (they differ only by the value
            # function estimate) using lambda-return with coefficients `args.trace_lambda` and `args.gamma`.
            # You need to process episodes of individual workers independently, and note that
            # each worker might have generated multiple episodes, the last one probably unfinished.
            
            # Extract data for agent a
            agent_rewards = rewards[:, :, a]  # [worker_steps, envs]
            agent_values = values[:, :, a]  # [worker_steps, envs]
            agent_actions = actions[:, :, a]  # [worker_steps, envs]
            agent_action_probs = action_probs[:, :, a]  # [worker_steps, envs]
            
            # Calculate advantages and returns using GAE
            advantages = np.zeros((args.worker_steps, args.envs), dtype=np.float32)
            returns = np.zeros((args.worker_steps, args.envs), dtype=np.float32)
            
            # Get the value of the last state to bootstrap from
            last_values = agents[a].predict_values(state)
            
            # Initialize the next value and next advantage for bootstrapping
            next_value = last_values
            next_advantage = 0
            
            # Calculate advantages and returns (backward)
            for t in reversed(range(args.worker_steps)):
                # If done, use 0 as the next value for bootstrapping
                masks = 1.0 - dones[t].astype(np.float32)
                
                # Calculate TD-error
                delta = agent_rewards[t] + args.gamma * next_value * masks - agent_values[t]
                
                # Calculate advantage using GAE
                advantages[t] = delta + args.gamma * args.trace_lambda * next_advantage * masks
                
                # Update for next iteration
                next_value = agent_values[t]
                next_advantage = advantages[t]
                returns[t] = advantages[t] + agent_values[t]
            
            # Reshape data for training
            train_states = states.reshape(-1, states.shape[-1])
            train_actions = agent_actions.reshape(-1)
            train_action_probs = agent_action_probs.reshape(-1)
            train_advantages = advantages.reshape(-1)
            train_returns = returns.reshape(-1)
            
            # Normalize advantages for more stable training
            train_advantages = (train_advantages - train_advantages.mean()) / (train_advantages.std() + 1e-8)

            # Train the agent `a` for `args.epochs` using the collected data. In every epoch,
            # you should randomly sample batches of size `args.batch_size` from the collected data.
            # A possible approach is to create a dataset of `(states, actions, action_probs, advantages, returns)`
            # quintuples using a single `torch.utils.data.StackDataset` and then use a dataloader.
            
            # Create dataset
            dataset = TensorDataset(
                torch.tensor(train_states, dtype=torch.float32),
                torch.tensor(train_actions, dtype=torch.int64),
                torch.tensor(train_action_probs, dtype=torch.float32),
                torch.tensor(train_advantages, dtype=torch.float32),
                torch.tensor(train_returns, dtype=torch.float32)
            )
            
            # Train for multiple epochs
            for _ in range(args.epochs):
                # Create a new dataloader for each epoch to reshuffle the data
                dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
                
                # Train on mini-batches
                for batch_states, batch_actions, batch_action_probs, batch_advantages, batch_returns in dataloader:
                    agents[a].train(batch_states, batch_actions, batch_action_probs, batch_advantages, batch_returns)

        # Periodic evaluation
        iteration += 1
        if iteration % args.evaluate_each == 0:
            returns = [evaluate_episode() for _ in range(args.evaluate_for)]
            mean_return = np.mean(returns)
            std_return = np.std(returns)
            print(f"Iteration {iteration}, mean return: {mean_return:.2f} ± {std_return:.2f}")
            
            # Check if the environment is solved
            if mean_return >= 500:
                print(f"Environment solved in {iteration} iterations!")
                # Save all agents
                for i in range(args.agents):
                    agents[i].save_actor(f"multi_collect_agent_{i}.pt")
                training = False
            elif mean_return >= 450:  # Save checkpoint if doing well
                print(f"Saving checkpoint at iteration {iteration} with return {mean_return:.2f}")
                for i in range(args.agents):
                    agents[i].save_actor(f"multi_collect_agent_{i}.pt")

    # Load the trained models before final evaluation
    for i in range(args.agents):
        try:
            agents[i].load_actor(f"multi_collect_agent_{i}.pt")
            print(f"Loaded model for agent {i}")
        except:
            print(f"Warning: Could not load model for agent {i}")

    # Final evaluation
    while True:
        evaluate_episode(start_evaluation=True)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)

    # Create the environment
    main_env = npfl139.EvaluationEnv(gym.make("MultiCollect-v0", agents=main_args.agents), main_args.seed, main_args.render_each)

    main(main_env, main_args)