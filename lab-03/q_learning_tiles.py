#!/usr/bin/env python3
import argparse 

import gymnasium as gym
import numpy as np

import npfl139
npfl139.require_version("2425.3")

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
# For these and any other arguments you add, ReCodEx will keep your default value.
parser.add_argument("--alpha", default=0.1, type=float, help="Learning rate.")
parser.add_argument("--epsilon", default=0.5, type=float, help="Exploration factor.")
parser.add_argument("--epsilon_final", default=0.01, type=float, help="Final exploration factor.")
parser.add_argument("--epsilon_final_at", default=1500, type=int, help="Training episodes.")
parser.add_argument("--gamma", default=1, type=float, help="Discounting factor.")
parser.add_argument("--tiles", default=8, type=int, help="Number of tiles.")

"""
    The state returned by the env.step method is a list containing weight indices of the current state 
    (i.e., the feature vector of the state consists of zeros and ones, and only the indices of the ones are returned). 
    The action-value function q is therefore approximated as a sum of the weights whose indices are returned by env.step
    because in tile coding features are binary values (0 or 1) indicating which tiles are activated by a particular state.

    The env.observation_space.nvec returns a list, where the i-th element is a number of weights used by first i elements of state.
    Notably, env.observation_space.nvec[-1] is the total number of the weights.
"""

def main(env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
    # Set the random seed.
    npfl139.startup(args.seed)

    # Initialize weights, number of weights * number of actions
    W = np.zeros([env.observation_space.nvec[-1], env.action_space.n])
    epsilon = args.epsilon
    alpha = args.alpha
    def get_q_values(state_indices):
        # Selects the rows from the weight matrix that correspond to the 8 active feature/tiles (state_indices), 
        # resulting in a matrix with shape (number_of_active_features, output_dim = number_of_actions)
        # and then sum those rows, returning a vector of length number_of_actions, 
        # where each element is the estimated Q-value for one action
        return W[state_indices].sum(axis=0)
        # In Q-learning with linear function approximation:
        #       Q(s,a)=∑_{i∈active features} W[i,a]
        # The Q-value for an action a is the sum of the weights at the active feature indices.
        # Instead of computing Q-values using all state features, we only sum over active features.

    def choose_action(state_indices, epsilon):
        # Choose an action using ε-greedy strategy
        if np.random.rand() < epsilon:
            return env.action_space.sample()  # Explore
        return np.argmax(get_q_values(state_indices))  # Exploit

    for _ in range (2500):
        state_indices, done = env.reset()[0], False
        while not done:
            # Choose an action using ε-greedy
            action = choose_action(state_indices, epsilon)

            next_state_indices, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Compute TD target and TD error
            q_next = np.max(get_q_values(next_state_indices)) if not done else 0
            td_target = reward + args.gamma * q_next
            td_error = td_target - get_q_values(state_indices)[action]

            # Update relevant weights
            W[state_indices, action] += alpha * td_error

            state_indices = next_state_indices

        alpha *= 0.99
        # Adjust epsilon for exploration decay
        if args.epsilon_final_at:
            epsilon = np.interp(env.episode + 1, [0, args.epsilon_final_at], [args.epsilon, args.epsilon_final])

    # Final evaluation (greedy policy)
    while True:
        state_indices, done = env.reset(start_evaluation=True)[0], False
        while not done:
            action = np.argmax(get_q_values(state_indices))  # Greedy action
            state_indices, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)

    # Create the environment
    main_env = npfl139.EvaluationEnv(
        npfl139.DiscreteMountainCarWrapper(gym.make("MountainCar1000-v0"), tiles=main_args.tiles),
        main_args.seed, main_args.render_each)

    main(main_env, main_args)
