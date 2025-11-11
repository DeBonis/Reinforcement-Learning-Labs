#!/usr/bin/env python3
import argparse
import collections

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import npfl139
npfl139.require_version("2425.11")
from npfl139.board_games import AZQuiz, AZQuizRandomized

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--recodex", default=True, action="store_true", help="Running in ReCodEx")
parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# For these and any other arguments you add, ReCodEx will keep your default value.
parser.add_argument("--alpha", default=0.3, type=float, help="MCTS root Dirichlet alpha")
parser.add_argument("--batch_size", default=256, type=int, help="Number of game positions to train on.")
parser.add_argument("--epsilon", default=0.25, type=float, help="MCTS exploration epsilon in root")
parser.add_argument("--evaluate_each", default=1, type=int, help="Evaluate each number of iterations.")
parser.add_argument("--learning_rate", default=0.001, type=float, help="Learning rate.")
parser.add_argument("--model_path", default="az_quiz_rand.pt", type=str, help="Model path")
parser.add_argument("--num_simulations", default=1, type=int, help="Number of simulations in one MCTS.")
parser.add_argument("--replay_buffer_length", default=50000, type=int, help="Replay buffer max length.")
parser.add_argument("--sampling_moves", default=20, type=int, help="Sampling moves.")
parser.add_argument("--show_sim_games", default=False, action="store_true", help="Show simulated games.")
parser.add_argument("--sim_games", default=15, type=int, help="Simulated games to generate in every iteration.")
parser.add_argument("--train_for", default=5, type=int, help="Update steps in every iteration.")

# Define ReplayBufferEntry
ReplayBufferEntry = collections.namedtuple("ReplayBufferEntry", ["board", "policy", "outcome"])

class Agent:
    # Use GPU if available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(self, args: argparse.Namespace):
        # Define the neural network model
        class AZQuizModel(nn.Module):
            def __init__(self):
                super().__init__()
                # Input: board representation with 4 channels
                # 5 convolutional layers with 3x3 kernel and 64 filters
                self.conv1 = nn.Conv2d(4, 64, kernel_size=3, padding=1)
                self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
                self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
                self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
                self.conv5 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
                
                # Policy head
                self.policy_conv = nn.Conv2d(64, 2, kernel_size=3, padding=1)
                self.policy_fc = nn.Linear(2 * 7 * 7, AZQuiz.ACTIONS)
                
                # Value head
                self.value_conv = nn.Conv2d(64, 2, kernel_size=3, padding=1)
                self.value_fc1 = nn.Linear(2 * 7 * 7, 64)
                self.value_fc2 = nn.Linear(64, 1)
            
            def forward(self, x):
                # Common layers
                x = F.relu(self.conv1(x))
                x = F.relu(self.conv2(x))
                x = F.relu(self.conv3(x))
                x = F.relu(self.conv4(x))
                x = F.relu(self.conv5(x))
                
                # Policy head
                policy = F.relu(self.policy_conv(x))
                policy = policy.view(policy.size(0), -1)  # Flatten
                policy_logits = self.policy_fc(policy)
                
                # Value head
                value = F.relu(self.value_conv(x))
                value = value.view(value.size(0), -1)  # Flatten
                value = F.relu(self.value_fc1(value))
                value = torch.tanh(self.value_fc2(value))
                
                return policy_logits, value
        
        self._model = AZQuizModel().to(self.device)
        self._optimizer = torch.optim.AdamW(self._model.parameters(), lr=args.learning_rate)

    @classmethod
    def load(cls, path: str, args: argparse.Namespace) -> "Agent":
        # A static method returning a new Agent loaded from the given path.
        agent = Agent(args)
        agent._model.load_state_dict(torch.load(path, map_location=agent.device))
        return agent

    def save(self, path: str) -> None:
        torch.save(self._model.state_dict(), path)

    @npfl139.typed_torch_function(device, torch.float32, torch.float32, torch.float32)
    def train(self, boards: torch.Tensor, target_policies: torch.Tensor, target_values: torch.Tensor) -> None:
        self._model.train()
        self._optimizer.zero_grad()
        
        # Forward pass
        policy_logits, value = self._model(boards)
        
        # Calculate losses
        # For policy: we need cross-entropy loss between policy logits and target policy
        policy_loss = F.cross_entropy(policy_logits, target_policies)
        
        # For value: MSE loss between predicted value and actual outcome
        value_loss = F.mse_loss(value.squeeze(-1), target_values)
        
        # Combined loss
        total_loss = policy_loss + value_loss
        
        # Backward pass and optimize
        total_loss.backward()
        self._optimizer.step()

    @npfl139.typed_torch_function(device, torch.float32)
    def predict(self, boards: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        self._model.eval()
        with torch.no_grad():
            policy_logits, value = self._model(boards)
            
            # Apply softmax to get policy probabilities
            policy = F.softmax(policy_logits, dim=1)
            
            # Convert to numpy
            policy_np = policy.cpu().numpy()
            value_np = value.cpu().numpy().squeeze(-1)
            
            return policy_np, value_np

    def board_features(self, game: AZQuiz) -> np.ndarray:
        # Create a representation of the game board suitable for the neural network
        # We want to ensure the current player is always player 0
        
        # Clone the game, optionally swapping players so current player is always 0
        game_clone = game.clone(swap_players=(game.to_play == 1))
        
        # Get the board features (from AZQuiz.board_features which returns channels with one-hot encoding)
        # Shape will be (7, 7, 4) with padded zeroes for the triangle
        features = game_clone.board_features
        
        # Reshape to (4, 7, 7) format for PyTorch convolutional layers (channels first)
        features = np.transpose(features, (2, 0, 1))
        
        return features


class MCTNode:
    def __init__(self, prior: float | None):
        self.prior = prior  # Prior probability from the agent.
        self.game = None    # If the node is evaluated, the corresponding game instance.
        self.children = {}  # If the node is evaluated, mapping of valid actions to the child `MCTNode`s.
        self.visit_count = 0
        self.total_value = 0

    def value(self) -> float:
        # Return the value of the current node, handling zero visit case
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count

    def is_evaluated(self) -> bool:
        # A node is evaluated if it has non-zero `self.visit_count`.
        # In such case `self.game` is not None.
        return self.visit_count > 0

    def evaluate(self, game: AZQuiz, agent: Agent) -> None:
        # Each node can be evaluated at most once
        assert self.game is None
        self.game = game

        # If the game has ended, compute the value directly
        outcome = game.outcome(game.to_play)
        if outcome is not None:
            # Map the outcome to a value: win = 1, loss = -1
            value = 1.0 if outcome == AZQuiz.Outcome.WIN else -1.0
        else:
            # Otherwise, use the given agent to evaluate the current game
            board_features = agent.board_features(game)
            # Convert to batch of size 1 for the neural network
            board_tensor = np.expand_dims(board_features, axis=0)
            # Get policy and value from the network
            policy, value_array = agent.predict(board_tensor)
            value = value_array[0]  # Extract the single scalar value
            
            # For all valid actions, populate the children with nodes with priors from policy
            for action in game.valid_actions():
                self.children[action] = MCTNode(prior=policy[0, action])

        self.total_value = value
        self.visit_count = 1

    def add_exploration_noise(self, epsilon: float, alpha: float) -> None:
        # Add exploration noise to the children priors using Dirichlet distribution
        actions = list(self.children.keys())
        if not actions:  # No children (terminal state)
            return
            
        # Generate Dirichlet noise for valid actions
        noise = np.random.dirichlet([alpha] * len(actions))
        
        # Mix noise with original priors
        for i, action in enumerate(actions):
            child = self.children[action]
            child.prior = (1 - epsilon) * child.prior + epsilon * noise[i]

    def select_child(self) -> tuple[int, "MCTNode"]:
        # Select a child according to the PUCT formula
        def ucb_score(action, child):
            # Q(s, a): estimated value, needs to be inverted since it's from the opponent's perspective
            q_value = -child.value() if child.is_evaluated() else 0.0
            
            # Calculate C(s) as in AlphaZero
            c_base = 19652.0
            c_init = 1.25
            c_factor = np.log((1 + self.visit_count + c_base) / c_base) + c_init
            
            # Exploration term: C(s) * P(s, a) * sqrt(N(s)) / (1 + N(s, a))
            exploration = c_factor * child.prior * np.sqrt(self.visit_count) / (1 + child.visit_count)
            
            return q_value + exploration

        # Calculate scores for all children
        actions_and_children = list(self.children.items())
        scores = [ucb_score(action, child) for action, child in actions_and_children]
        
        # Find the index of the highest score
        best_idx = np.argmax(scores)
        best_action, best_child = actions_and_children[best_idx]
        
        return best_action, best_child


def mcts(game: AZQuiz, agent: Agent, args: argparse.Namespace, explore: bool) -> np.ndarray:
    # Run the MCTS search and return the policy proportional to the visit counts,
    # optionally including exploration noise to the root children.
    root = MCTNode(None)
    root.evaluate(game, agent)
    if explore:
        root.add_exploration_noise(args.epsilon, args.alpha)

    # Perform the `args.num_simulations` number of MCTS simulations.
    for _ in range(args.num_simulations):
        # Starting in the root node, traverse the tree using `select_child()`,
        # until a `node` without `children` or an unevaluated node is found
        node = root
        path = [node]  # Track the path for backpropagation
        game_instance = game.clone()  # Clone the game for simulation
        
        # Select phase: descend the tree to a leaf node
        while node.is_evaluated() and node.children:
            action, node = node.select_child()
            
            # For stochastic games, we need to sample the outcome
            # Get all possible outcomes for this action
            possible_outcomes = game_instance.all_moves(action)
            
            # Sample one outcome based on the probabilities
            probabilities = [prob for prob, _ in possible_outcomes]
            outcome_idx = np.random.choice(len(possible_outcomes), p=probabilities)
            _, game_instance = possible_outcomes[outcome_idx]
            
            path.append(node)
        
        # If the node has not been evaluated, evaluate it
        if not node.is_evaluated():
            node.evaluate(game_instance, agent)
        
        # Get the value of the node for backpropagation
        value = node.value()
        
        # Backpropagate: Update all parents with the new value
        # We need to account for the stochastic nature during backpropagation
        for i in range(len(path) - 1):
            # Invert value when going up one level (opponent's perspective)
            value = -value
            
            # Update statistics
            parent = path[i]
            parent.visit_count += 1
            parent.total_value += value

    # Compute a policy proportional to visit counts of the root children
    policy = np.zeros(AZQuiz.ACTIONS, dtype=np.float32)
    
    # Fill in the policy for valid actions based on visit counts
    total_visits = sum(child.visit_count for child in root.children.values())
    if total_visits > 0:  # Avoid division by zero
        for action, child in root.children.items():
            policy[action] = child.visit_count / total_visits
    
    return policy


def sim_game(agent: Agent, args: argparse.Namespace) -> list[ReplayBufferEntry]:
    # Simulate a game, return a list of `ReplayBufferEntry`s.
    # Use the randomized version for training
    game = AZQuizRandomized()
    replay_buffer_entries = []
    
    # Keep track of boards and policies during the game
    boards = []
    policies = []
    
    while not game.outcome(game.to_play):
        # Run the MCTS with exploration
        policy = mcts(game, agent, args, explore=True)
        
        # Save current state for the replay buffer
        boards.append(agent.board_features(game))
        policies.append(policy)
        
        # Select an action, either by sampling or greedily
        valid_actions = game.valid_actions()
        if len(valid_actions) == 0:
            break
            
        if game.board.sum() < args.sampling_moves:
            # Sample an action from the policy
            # Create a probability distribution over valid actions
            valid_policy = np.array([policy[a] for a in valid_actions])
            valid_policy /= valid_policy.sum() + 1e-8  # Normalize
            action_idx = np.random.choice(len(valid_actions), p=valid_policy)
            action = valid_actions[action_idx]
        else:
            # Choose the action with highest probability
            action = valid_actions[np.argmax([policy[a] for a in valid_actions])]
        
        # Make the move (this will handle the randomized outcome automatically)
        game.move(action)
    
    # Determine the final outcome for each saved state
    outcome = game.outcome(0)  # Outcome for player 0
    if outcome == AZQuiz.Outcome.WIN:
        final_value = 1.0
    elif outcome == AZQuiz.Outcome.LOSS:
        final_value = -1.0
    else:
        final_value = 0.0  # Draw or unfinished (shouldn't happen)
    
    # Create replay buffer entries with correct outcome values for each player
    for i, (board, policy) in enumerate(zip(boards, policies)):
        # The value depends on which player's turn it was
        # If i is even, it was player 0's turn, otherwise player 1's turn
        player_value = final_value if i % 2 == 0 else -final_value
        replay_buffer_entries.append(ReplayBufferEntry(board, policy, player_value))
    
    return replay_buffer_entries


def train(args: argparse.Namespace) -> Agent:
    # Perform training
    agent = Agent(args)
    replay_buffer = npfl139.MonolithicReplayBuffer(max_length=args.replay_buffer_length)

    iteration = 0
    training = True
    best_score = 0
    while training:
        iteration += 1

        # Generate simulated games
        for _ in range(args.sim_games):
            game = sim_game(agent, args)
            replay_buffer.extend(game)

            # If required, show the generated game
            if args.show_sim_games:
                pass

        # Train
        for _ in range(args.train_for):
            # Sample batch_size positions from the replay buffer
            if len(replay_buffer) < args.batch_size:
                continue  # Skip training if not enough samples
                
            # This returns a named tuple with batch_size entries
            batch = replay_buffer.sample(args.batch_size)
            
            # Extract the data directly from the named tuple fields
            # The batch has the same fields as ReplayBufferEntry
            boards = batch.board    # Already a numpy array of shape [batch_size, 4, 7, 7]
            policies = batch.policy  # Already a numpy array of shape [batch_size, AZQuiz.ACTIONS]
            values = batch.outcome   # Already a numpy array of shape [batch_size]
            
            # Convert to PyTorch tensors
            board_tensor = torch.tensor(boards, dtype=torch.float32)
            policy_tensor = torch.tensor(policies, dtype=torch.float32)
            value_tensor = torch.tensor(values, dtype=torch.float32)
            
            # Run training step
            agent.train(board_tensor, policy_tensor, value_tensor)

        # Evaluate
        if iteration % args.evaluate_each == 0:
            score = npfl139.board_games.evaluate(
                AZQuizRandomized, 
                [Player(agent, argparse.Namespace(num_simulations=0)),
                 AZQuiz.player_from_name("simple_heuristic")(seed=args.seed)],
                games=100, first_chosen=False, render=False, verbose=False,
            )
            print("Evaluation after iteration {}: {:.1f}%".format(iteration, 100 * score), flush=True)
            
            # Save the model
            if score > best_score:
                best_score = score
                agent.save(args.model_path)
                print("Saved agent with new best score: {:.1f}%".format(100 * score))
            
            # Stop training if we reached a sufficient threshold
            if score > 0.97:
                print("Reached target performance, stopping training")
                training = False

    return agent


class Player(npfl139.board_games.BoardGamePlayer[AZQuiz]):
    def __init__(self, agent: Agent, args: argparse.Namespace):
        self.agent = agent
        self.args = args

    def play(self, game: AZQuiz) -> int:
        # Predict a best possible action
        if self.args.num_simulations == 0:
            # If no simulations should be performed, use directly the policy from the agent
            board_features = self.agent.board_features(game)
            board_tensor = np.expand_dims(board_features, axis=0)
            policy, _ = self.agent.predict(board_tensor)
            policy = policy[0]  # Extract from batch dimension
        else:
            # Otherwise run MCTS without exploration
            policy = mcts(game, self.agent, self.args, explore=False)

        # Select a valid action with the largest probability
        return max(game.valid_actions(), key=lambda action: policy[action])

########
# Main #
########
def main(args: argparse.Namespace) -> Player:
    # Set the random seed and the number of threads.
    npfl139.startup(args.seed, args.threads)
    npfl139.global_keras_initializers()  # Use Keras-style Xavier parameter initialization.

    if args.recodex:
        # Load the trained agent
        agent = Agent.load(args.model_path, args)
    else:
        # Perform training
        agent = train(args)
        # Save the final model
        agent.save(args.model_path)

    return Player(agent, args)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)

    player = main(main_args)

    # Run an evaluation versus the simple heuristic with the same parameters as in ReCodEx.
    npfl139.board_games.evaluate(
        AZQuizRandomized, [player, AZQuiz.player_from_name("simple_heuristic")(seed=main_args.seed)],
        games=560, first_chosen=False, render=False, verbose=True,
    )