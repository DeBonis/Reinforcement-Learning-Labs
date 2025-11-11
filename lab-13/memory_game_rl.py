#!/usr/bin/env python3
import argparse
import os

import gymnasium as gym
import numpy as np
import torch

import npfl139
npfl139.require_version("2425.13")

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--cards", default=4, type=int, help="Number of cards in the memory game.")
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")
parser.add_argument("--seed", default=None, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# If you add more arguments, ReCodEx will keep them with your default values.
parser.add_argument("--batch_size", default=32, type=int, help="Number of episodes to train on.")
parser.add_argument("--gradient_clipping", default=1.0, type=float, help="Gradient clipping.")
parser.add_argument("--entropy_regularization", default=0.1, type=float, help="Entropy regularization weight.")
parser.add_argument("--evaluate_each", default=100, type=int, help="Evaluate each number of episodes.")
parser.add_argument("--evaluate_for", default=10, type=int, help="Evaluate for number of episodes.")
parser.add_argument("--hidden_layer", default=None, type=int, help="Hidden layer size; default 8*`cards`")
parser.add_argument("--memory_cells", default=None, type=int, help="Number of memory cells; default 2*`cards`")
parser.add_argument("--memory_cell_size", default=None, type=int, help="Memory cell size; default 3/2*`cards`")
parser.add_argument("--replay_buffer", default=None, type=int, help="Max replay buffer size; default batch_size")
parser.add_argument("--learning_rate", default=0.001, type=float, help="Learning rate.")

class Agent:
    # Use GPU if available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(self, env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
        self.args = args
        self.env = env
        
        # Exponential moving average for baseline (momentum 0.01)
        self.baseline = 0.0
        self.baseline_momentum = 0.01

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Create suitable layers.
                input_size = sum(env.observation_space.nvec)
                
                # Layers for generating read key
                self.read_key_hidden = torch.nn.Linear(input_size, args.hidden_layer)
                self.read_key_output = torch.nn.Linear(args.hidden_layer, args.memory_cell_size)
                
                # Layers for policy generation
                policy_input_size = input_size + args.memory_cell_size
                self.policy_hidden = torch.nn.Linear(policy_input_size, args.hidden_layer)
                self.policy_output = torch.nn.Linear(args.hidden_layer, env.action_space.n)

            def forward(self, memory, state):
                # Encode the input state, which is a (card, observation) pair,
                # by representing each element as one-hot and concatenating them, resulting
                # in a vector of length `sum(env.observation_space.nvec)`.
                encoded_input = torch.cat([torch.nn.functional.one_hot(torch.relu(state[:, i]), dim).float()
                                           for i, dim in enumerate(env.observation_space.nvec)], dim=-1)

                # Generate a read key for memory read from the encoded input, by using
                # a ReLU hidden layer of size `args.hidden_layer` followed by a dense layer
                # with `args.memory_cell_size` units and `tanh` activation (to keep the memory
                # content in limited range).
                read_key = torch.relu(self.read_key_hidden(encoded_input))
                read_key = torch.tanh(self.read_key_output(read_key))

                # Read the memory using the generated read key. Notably, compute cosine
                # similarity of the key and every memory row, apply softmax to generate
                # a weight distribution over the rows, and finally take a weighted average of
                # the memory rows.
                
                # Ensure memory has batch dimension
                if len(memory.shape) == 2:
                    # Single memory case: add batch dimension
                    memory_batch = memory.unsqueeze(0)
                    batch_size = 1
                else:
                    # Already has batch dimension
                    memory_batch = memory
                    batch_size = memory.shape[0]
                
                # Ensure read_key has proper shape
                if len(read_key.shape) == 1:
                    read_key = read_key.unsqueeze(0)
                
                # Normalize for cosine similarity
                read_key_norm = torch.nn.functional.normalize(read_key.unsqueeze(1), p=2, dim=2)
                memory_norm = torch.nn.functional.normalize(memory_batch, p=2, dim=2)
                
                # Compute cosine similarity: [batch_size, memory_cells]
                similarities = torch.sum(read_key_norm * memory_norm, dim=2)
                
                # Apply softmax to get weights: [batch_size, memory_cells]
                weights = torch.softmax(similarities, dim=1)
                
                # Weighted average of memory rows: [batch_size, memory_cell_size]
                read_value = torch.sum(weights.unsqueeze(2) * memory_batch, dim=1)

                # Using concatenated encoded input and the read value, use a ReLU hidden
                # layer of size `args.hidden_layer` followed by a dense layer with
                # `env.action_space.n` units to produce policy logits.
                policy_input = torch.cat([encoded_input, read_value], dim=-1)
                policy_hidden = torch.relu(self.policy_hidden(policy_input))
                policy_logits = self.policy_output(policy_hidden)

                # Perform memory write. For faster convergence, append directly
                # the `encoded_input` to the memory, i.e., add it as a first memory row, and drop
                # the last memory row to keep memory size constant.
                new_row = encoded_input.unsqueeze(1)  # [batch_size, 1, memory_cell_size]
                new_memory_batch = torch.cat([new_row, memory_batch[:, :-1]], dim=1)
                
                # Return memory in same format as input
                if len(memory.shape) == 2:
                    new_memory = new_memory_batch.squeeze(0)
                else:
                    new_memory = new_memory_batch

                # Return the updated memory and the policy
                return new_memory, policy_logits

        # Create the agent
        self._model = Model().to(self.device)

        # Create an optimizer and a loss function.
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=args.learning_rate)

    def zero_memory(self):
        # Return an empty memory. It should be a tensor
        # with shape `[self.args.memory_cells, self.args.memory_cell_size]` on `self.device`.
        return torch.zeros(self.args.memory_cells, self.args.memory_cell_size, device=self.device)

    @npfl139.typed_torch_function(device, torch.int64, torch.int64, torch.float32)
    def _train(self, states, actions, returns):
        # Train the network given a batch of sequences of `states`
        # (each being a (card, symbol) pair), sampled `actions` and observed `returns`.
        # Specifically, start with a batch of empty memories, and run the agent
        # sequentially as many times as necessary, using `actions` as actions.
        #
        # Use the REINFORCE algorithm, optionally with a baseline. Note that
        # I use a baseline, but not a baseline computed by a neural network;
        # instead, for every time step, I track exponential moving average of
        # observed returns, with momentum 0.01. Furthermore, I use entropy regularization
        # with coefficient `args.entropy_regularization`.
        
        self._model.train()
        batch_size = states.shape[0]
        max_length = states.shape[1]
        
        # Initialize batch of empty memories
        memories = self.zero_memory().unsqueeze(0).repeat(batch_size, 1, 1)
        
        total_loss = 0.0
        total_entropy_loss = 0.0
        num_steps = 0
        
        # Process sequences step by step
        for t in range(max_length):
            # Get states, actions, and returns for this timestep
            current_states = states[:, t]
            current_actions = actions[:, t]
            current_returns = returns[:, t]
            
            # Create mask for valid entries (non-negative actions indicate valid steps)
            mask = current_actions >= 0
            
            if mask.any():
                # Forward pass
                memories, logits = self._model(memories, current_states)
                
                # Get policy distribution
                log_probs = torch.log_softmax(logits, dim=-1)
                probs = torch.softmax(logits, dim=-1)
                
                # Select valid entries
                valid_log_probs = log_probs[mask]
                valid_actions = current_actions[mask]
                valid_returns = current_returns[mask]
                valid_probs = probs[mask]
                
                if valid_log_probs.shape[0] > 0:
                    # Compute log probabilities of taken actions
                    action_log_probs = valid_log_probs.gather(1, valid_actions.unsqueeze(1)).squeeze(1)
                    
                    # Update baseline with exponential moving average
                    for ret in valid_returns:
                        if self.baseline == 0.0:
                            self.baseline = ret.item()
                        else:
                            self.baseline = (1 - self.baseline_momentum) * self.baseline + self.baseline_momentum * ret.item()
                    
                    # Compute advantages (returns - baseline)
                    advantages = valid_returns - self.baseline
                    
                    # REINFORCE loss (negative because we want to maximize)
                    policy_loss = -torch.mean(action_log_probs * advantages)
                    
                    # Entropy regularization (encourage exploration)
                    entropy = -torch.sum(valid_probs * torch.log(valid_probs + 1e-8), dim=1)
                    entropy_loss = -self.args.entropy_regularization * torch.mean(entropy)
                    
                    # Total loss
                    loss = policy_loss + entropy_loss
                    
                    total_loss += policy_loss.item() * valid_log_probs.shape[0]
                    total_entropy_loss += entropy_loss.item() * valid_log_probs.shape[0]
                    num_steps += valid_log_probs.shape[0]
        
        # Compute average loss and backpropagate
        if num_steps > 0:
            avg_policy_loss = total_loss / num_steps
            avg_entropy_loss = total_entropy_loss / num_steps
            total_avg_loss = avg_policy_loss + avg_entropy_loss
            
            self._optimizer.zero_grad()
            
            # Recompute loss for backpropagation
            memories = self.zero_memory().unsqueeze(0).repeat(batch_size, 1, 1)
            total_loss_for_backprop = 0.0
            
            for t in range(max_length):
                current_states = states[:, t]
                current_actions = actions[:, t]
                current_returns = returns[:, t]
                mask = current_actions >= 0
                
                if mask.any():
                    memories, logits = self._model(memories, current_states)
                    log_probs = torch.log_softmax(logits, dim=-1)
                    probs = torch.softmax(logits, dim=-1)
                    
                    valid_log_probs = log_probs[mask]
                    valid_actions = current_actions[mask]
                    valid_returns = current_returns[mask]
                    valid_probs = probs[mask]
                    
                    if valid_log_probs.shape[0] > 0:
                        action_log_probs = valid_log_probs.gather(1, valid_actions.unsqueeze(1)).squeeze(1)
                        advantages = valid_returns - self.baseline
                        policy_loss = -torch.mean(action_log_probs * advantages)
                        
                        entropy = -torch.sum(valid_probs * torch.log(valid_probs + 1e-8), dim=1)
                        entropy_loss = -self.args.entropy_regularization * torch.mean(entropy)
                        
                        total_loss_for_backprop += policy_loss + entropy_loss
            
            total_loss_for_backprop.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self._model.parameters(), self.args.gradient_clipping)
            
            self._optimizer.step()
            
            return total_avg_loss
        return 0.0

    def train(self, episodes):
        # Given a list of episodes, prepare the arguments
        # of the self._train method, and execute it.
        
        # Find maximum episode length
        max_length = max(len(episode) for episode in episodes)
        batch_size = len(episodes)
        
        # Prepare padded states, actions, and returns
        states = np.full((batch_size, max_length, 2), -1, dtype=np.int64)
        actions = np.full((batch_size, max_length), -1, dtype=np.int64)
        returns = np.zeros((batch_size, max_length), dtype=np.float32)
        
        for i, episode in enumerate(episodes):
            episode_length = len(episode)
            
            for j in range(episode_length):
                state, action, reward = episode[j]
                states[i, j] = state
                actions[i, j] = action
                # returns will be computed below
        
        # Compute returns for each episode
        for i, episode in enumerate(episodes):
            episode_length = len(episode)
            episode_returns = []
            
            # Compute returns (sum of future rewards)
            for t in range(episode_length):
                ret = sum(step[2] for step in episode[t:])  # sum rewards from t to end
                episode_returns.append(ret)
            
            # Store returns
            for j in range(episode_length):
                returns[i, j] = episode_returns[j]
        
        # Train the model
        return self._train(states, actions, returns)

    @npfl139.typed_torch_function(device, torch.float32, torch.int64)
    def predict(self, memory, state):
        self._model.eval()
        with torch.no_grad():
            memory, logits = self._model(memory, state)
            return memory, torch.softmax(logits, dim=-1)


def main(env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
    # Set the random seed and the number of threads.
    npfl139.startup(args.seed, args.threads)
    npfl139.global_keras_initializers()  # Use Keras-style Xavier parameter initialization.

    # Post-process arguments to default values if not overridden on the command line.
    if args.hidden_layer is None:
        args.hidden_layer = 8 * args.cards
    if args.memory_cells is None:
        args.memory_cells = 2 * args.cards
    if args.memory_cell_size is None:
        args.memory_cell_size = 3 * args.cards // 2
    if args.replay_buffer is None:
        args.replay_buffer = args.batch_size
    assert sum(env.observation_space.nvec) == args.memory_cell_size

    # Construct the agent.
    agent = Agent(env, args)

    def evaluate_episode(start_evaluation: bool = False, logging: bool = True) -> float:
        state, memory = env.reset(start_evaluation=start_evaluation, logging=logging)[0], agent.zero_memory()
        rewards, done = 0, False
        while not done:
            # Find out which action to use (greedy for evaluation).
            memory, action_probs = agent.predict(memory, np.array([state], dtype=np.int64))
            action = np.argmax(action_probs[0])
            
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            rewards += reward
        return rewards

    # Training
    replay_buffer = npfl139.ReplayBuffer(max_length=args.replay_buffer)
    training = True
    while training:
        # Generate required number of episodes
        for _ in range(args.evaluate_each):
            state, memory, episode, done = env.reset()[0], agent.zero_memory(), [], False
            while not done:
                # Choose an action according to the generated distribution (sample for exploration).
                memory, action_probs = agent.predict(memory, np.array([state], dtype=np.int64))
                action_probs_np = action_probs[0]
                action = np.random.choice(len(action_probs_np), p=action_probs_np)

                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                episode.append([state, action, reward])
                state = next_state

            replay_buffer.append(episode)

            # Train the network if enough data is available
            if len(replay_buffer) >= args.batch_size:
                agent.train(replay_buffer.sample(args.batch_size, np.random, replace=False))

        # Periodic evaluation
        returns = [evaluate_episode() for _ in range(args.evaluate_for)]
        avg_return = np.mean(returns)
        print(f"Average return: {avg_return:.2f}")

        # Check if we should continue training (optional stopping condition)
        if avg_return >= 2:
            training = False

    # Final evaluation
    while True:
        evaluate_episode(start_evaluation=True)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)

    # Create the environment
    main_env = npfl139.EvaluationEnv(
        gym.make("MemoryGame-v0", cards=main_args.cards), main_args.seed, main_args.render_each)

    main(main_env, main_args)