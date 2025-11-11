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

parser.add_argument(
    "--recodex", default=True, action="store_true", help="Running in ReCodEx"
)

parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")

parser.add_argument("--seed", default=None, type=int, help="Random seed.")

parser.add_argument(
    "--threads", default=1, type=int, help="Maximum number of threads to use."
)

# For these and any other arguments you add, ReCodEx will keep your default value.

parser.add_argument(
    "--alpha", default=0.3, type=float, help="MCTS root Dirichlet alpha"
)

parser.add_argument(
    "--batch_size", default=256, type=int, help="Number of game positions to train on."
)

parser.add_argument(
    "--epsilon", default=0.25, type=float, help="MCTS exploration epsilon in root"
)

parser.add_argument(
    "--evaluate_each", default=1, type=int, help="Evaluate each number of iterations."
)

parser.add_argument("--learning_rate", default=0.001, type=float, help="Learning rate.")

parser.add_argument(
    "--model_path", default="az_quiz_randomized.pt", type=str, help="Model path"
)

parser.add_argument(
    "--num_simulations", default=0, type=int, help="Number of simulations in one MCTS."
)

parser.add_argument(
    "--replay_buffer_length", default=100000, type=int, help="Replay buffer max length."
)

parser.add_argument("--sampling_moves", default=20, type=int, help="Sampling moves.")

parser.add_argument(
    "--show_sim_games", default=False, action="store_true", help="Show simulated games."
)

parser.add_argument(
    "--sim_games",
    default=25,
    type=int,
    help="Simulated games to generate in every iteration.",
)

parser.add_argument(
    "--train_for", default=5, type=int, help="Update steps in every iteration."
)


# Define ReplayBufferEntry

ReplayBufferEntry = collections.namedtuple(
    "ReplayBufferEntry", ["board", "policy", "outcome"]
)


class Agent:

    # Use GPU if available.

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(self, args: argparse.Namespace):

        # Define the neural network model with batch normalization and residual connections

        class AZQuizModel(nn.Module):

            def __init__(self):

                super().__init__()

                # Input: board representation with 4 channels

                # Use fewer, wider layers with batch normalization

                self.conv1 = nn.Conv2d(4, 128, kernel_size=3, padding=1)

                self.bn1 = nn.BatchNorm2d(128)

                self.conv2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)

                self.bn2 = nn.BatchNorm2d(128)

                self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)

                self.bn3 = nn.BatchNorm2d(128)

                # Policy head - simplified

                self.policy_conv = nn.Conv2d(128, 32, kernel_size=1)

                self.policy_bn = nn.BatchNorm2d(32)

                self.policy_fc = nn.Linear(32 * 7 * 7, AZQuiz.ACTIONS)

                # Value head - simplified

                self.value_conv = nn.Conv2d(128, 32, kernel_size=1)

                self.value_bn = nn.BatchNorm2d(32)

                self.value_fc1 = nn.Linear(32 * 7 * 7, 256)

                self.value_fc2 = nn.Linear(256, 1)

                # Initialize weights

                for m in self.modules():

                    if isinstance(m, nn.Conv2d):

                        nn.init.kaiming_normal_(
                            m.weight, mode="fan_out", nonlinearity="relu"
                        )

                    elif isinstance(m, nn.Linear):

                        nn.init.kaiming_normal_(m.weight)

                        nn.init.constant_(m.bias, 0)

            def forward(self, x):

                # Common layers with residual connections

                residual = F.relu(self.bn1(self.conv1(x)))

                x = F.relu(self.bn2(self.conv2(residual)))

                x = F.relu(self.bn3(self.conv3(x))) + residual  # Skip connection

                # Policy head

                policy = F.relu(self.policy_bn(self.policy_conv(x)))

                policy = policy.view(policy.size(0), -1)  # Flatten

                policy_logits = self.policy_fc(policy)

                # Value head

                value = F.relu(self.value_bn(self.value_conv(x)))

                value = value.view(value.size(0), -1)  # Flatten

                value = F.relu(self.value_fc1(value))

                value = torch.tanh(self.value_fc2(value))

                return policy_logits, value

        self._model = AZQuizModel().to(self.device)

        self._optimizer = torch.optim.AdamW(
            self._model.parameters(), lr=args.learning_rate, weight_decay=1e-4
        )

    @classmethod
    def load(cls, path: str, args: argparse.Namespace) -> "Agent":

        # A static method returning a new Agent loaded from the given path.

        agent = Agent(args)

        agent._model.load_state_dict(
            torch.load(path, map_location=agent.device, weights_only=True)
        )

        return agent

    def save(self, path: str) -> None:

        torch.save(self._model.state_dict(), path)

    @npfl139.typed_torch_function(device, torch.float32, torch.float32, torch.float32)
    def train(
        self,
        boards: torch.Tensor,
        target_policies: torch.Tensor,
        target_values: torch.Tensor,
    ) -> None:

        self._model.train()

        self._optimizer.zero_grad()

        # Forward pass

        policy_logits, value = self._model(boards)

        # Calculate losses with better weighting

        policy_loss = F.cross_entropy(policy_logits, target_policies)

        value_loss = F.mse_loss(value.squeeze(-1), target_values)

        # Weighted combination - value loss is often more important early on

        total_loss = policy_loss + 0.5 * value_loss

        # Backward pass and optimize

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self._model.parameters(), max_norm=1.0
        )  # Gradient clipping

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

    def __init__(self, prior: float):

        self.prior = prior  # Prior probability from the agent.

        self.game = None  # If the node is evaluated, the corresponding game instance.

        self.children = (
            {}
        )  # If the node is evaluated, mapping of valid actions to the child `MCTNode`s.

        self.visit_count = 0

        self.total_value = 0.0

    def value(self) -> float:

        # Return the value of the current node, handling zero visit case

        if self.visit_count == 0:

            return 0.0

        return self.total_value / self.visit_count

    def is_evaluated(self) -> bool:

        # A node is evaluated if it has non-zero `self.visit_count`.

        # In such case `self.game` is not None.

        return self.visit_count > 0

    def evaluate(self, game: AZQuiz, agent: Agent) -> float:

        # Each node can be evaluated at most once

        assert self.game is None

        self.game = game.clone()  # Store a clone to avoid issues

        # If the game has ended, compute the value directly

        outcome = game.outcome(game.to_play)

        if outcome is not None:

            value = 1.0 if outcome == AZQuiz.Outcome.WIN else -1.0

        else:

            # Otherwise, use the given agent to evaluate the current game

            board_features = agent.board_features(game)

            board_tensor = np.expand_dims(board_features, axis=0)

            policy, value_array = agent.predict(board_tensor)

            value = float(value_array[0])

            # For all valid actions, populate the children

            valid_actions = game.valid_actions()

            policy_probs = policy[0]  # Extract from batch dimension

            for action in valid_actions:

                self.children[action] = MCTNode(prior=policy_probs[action])

        return value

    def add_exploration_noise(self, epsilon: float, alpha: float) -> None:

        # Add exploration noise to the children priors using Dirichlet distribution

        actions = list(self.children.keys())

        if not actions:

            return

        # Generate Dirichlet noise for valid actions

        noise = np.random.dirichlet([alpha] * len(actions))

        # Mix noise with original priors

        for i, action in enumerate(actions):

            child = self.children[action]

            child.prior = (1 - epsilon) * child.prior + epsilon * noise[i]

    def select_child(self, valid_actions=None):

        # Select a child according to the PUCT formula - simplified and faster

        def ucb_score(child):

            if child.visit_count == 0:

                return float("inf")  # Prioritize unvisited nodes

            # Q(s, a): estimated value (inverted for opponent)

            q_value = -child.value()

            # Simplified UCB formula - faster computation

            c_puct = 1.0

            exploration = (
                c_puct
                * child.prior
                * np.sqrt(self.visit_count)
                / (1 + child.visit_count)
            )

            return q_value + exploration

        # Filter children by valid actions if provided

        if valid_actions is not None:

            valid_children = {
                action: child
                for action, child in self.children.items()
                if action in valid_actions
            }

            if not valid_children:

                return None, None

            children_to_consider = valid_children

        else:

            children_to_consider = self.children

        # Find the best action more efficiently

        best_action = max(
            children_to_consider.keys(),
            key=lambda a: ucb_score(children_to_consider[a]),
        )

        return best_action, children_to_consider[best_action]


def mcts(
    game: AZQuiz, agent: Agent, args: argparse.Namespace, explore: bool
) -> np.ndarray:

    # Simplified MCTS for stochastic games - handle randomness in game simulation

    root = MCTNode(prior=0.0)

    root_value = root.evaluate(game, agent)

    root.visit_count = 1

    root.total_value = root_value

    if explore and root.children:

        root.add_exploration_noise(args.epsilon, args.alpha)

    # Perform simulations

    for _ in range(args.num_simulations):

        # Start from root

        node = root

        path = [node]

        game_copy = game.clone()

        # Selection: traverse tree until leaf

        while node.children and node.is_evaluated():

            # Only consider valid actions in current game state

            valid_actions = set(game_copy.valid_actions())

            valid_children = {
                action: child
                for action, child in node.children.items()
                if action in valid_actions
            }

            if not valid_children:

                break

            # Select from valid children only

            def ucb_score(child):

                if child.visit_count == 0:

                    return float("inf")

                q_value = -child.value()

                c_puct = 1.0

                exploration = (
                    c_puct
                    * child.prior
                    * np.sqrt(node.visit_count)
                    / (1 + child.visit_count)
                )

                return q_value + exploration

            action = max(
                valid_children.keys(), key=lambda a: ucb_score(valid_children[a])
            )

            node = valid_children[action]

            path.append(node)

            # Apply the action with randomness

            possible_outcomes = game_copy.all_moves(action)

            if len(possible_outcomes) > 0:

                # Sample outcome based on probabilities

                probs = [prob for prob, _ in possible_outcomes]

                idx = np.random.choice(len(possible_outcomes), p=probs)

                _, game_copy = possible_outcomes[idx]

        # Expansion and evaluation

        if not node.is_evaluated():

            value = node.evaluate(game_copy, agent)

            node.visit_count = 1

            node.total_value = value

        else:

            value = node.value()

        # Backpropagation - alternate signs going up the tree

        for i in range(len(path)):

            current_node = path[i]

            current_node.visit_count += 1

            # Alternate the sign of value as we go up the tree

            sign = (-1) ** i

            current_node.total_value += sign * value

    # Return policy based on visit counts - only for valid actions

    policy = np.zeros(AZQuiz.ACTIONS, dtype=np.float32)

    valid_actions = set(game.valid_actions())

    if root.children:

        # Only consider valid children for policy

        valid_children = {
            action: child
            for action, child in root.children.items()
            if action in valid_actions
        }

        total_visits = sum(child.visit_count for child in valid_children.values())

        if total_visits > 0:

            for action, child in valid_children.items():

                policy[action] = child.visit_count / total_visits

    return policy


def sim_game(agent: Agent, args: argparse.Namespace) -> list[ReplayBufferEntry]:

    # Simulate a game more efficiently

    game = AZQuiz(randomized=True)

    replay_buffer_entries = []

    boards = []

    policies = []

    move_count = 0

    while not game.outcome(game.to_play) and move_count < 100:  # Prevent infinite games

        # Run MCTS

        policy = mcts(game, agent, args, explore=True)

        # Save state

        boards.append(agent.board_features(game))

        policies.append(policy.copy())

        # Select action

        valid_actions = game.valid_actions()

        if len(valid_actions) == 0:

            break

        # Sample early, be greedy later

        if move_count < args.sampling_moves:

            # Sample proportionally to policy

            valid_probs = np.array([policy[a] for a in valid_actions])

            valid_probs /= valid_probs.sum() + 1e-8

            action_idx = np.random.choice(len(valid_actions), p=valid_probs)

            action = valid_actions[action_idx]

        else:

            # Greedy selection

            action = max(valid_actions, key=lambda a: policy[a])

        # Execute action with randomness

        possible_outcomes = game.all_moves(action)

        if len(possible_outcomes) > 0:

            probs = [prob for prob, _ in possible_outcomes]

            idx = np.random.choice(len(possible_outcomes), p=probs)

            _, game = possible_outcomes[idx]

        move_count += 1

    # Determine final outcome

    final_outcome = game.outcome(0)

    if final_outcome == AZQuiz.Outcome.WIN:

        final_value = 1.0

    elif final_outcome == AZQuiz.Outcome.LOSS:

        final_value = -1.0

    else:

        final_value = 0.0

    # Create replay entries

    for i, (board, policy) in enumerate(zip(boards, policies)):

        # Alternate value sign for each player

        player_value = final_value if i % 2 == 0 else -final_value

        replay_buffer_entries.append(ReplayBufferEntry(board, policy, player_value))

    return replay_buffer_entries


def train(args: argparse.Namespace) -> Agent:

    # Optimized training loop

    agent = Agent(args)

    replay_buffer = npfl139.MonolithicReplayBuffer(max_length=args.replay_buffer_length)

    iteration = 0

    best_score = 0

    while True:

        iteration += 1

        # Generate games

        for _ in range(args.sim_games):

            entries = sim_game(agent, args)

            if entries:  # Only add if game generated valid entries

                replay_buffer.extend(entries)

        # Training

        if len(replay_buffer) >= args.batch_size:

            for _ in range(args.train_for):

                batch = replay_buffer.sample(args.batch_size)

                # Convert to tensors

                boards = torch.tensor(batch.board, dtype=torch.float32)

                policies = torch.tensor(batch.policy, dtype=torch.float32)

                values = torch.tensor(batch.outcome, dtype=torch.float32)

                agent.train(boards, policies, values)

        # Evaluation

        if iteration % args.evaluate_each == 0:

            score = npfl139.board_games.evaluate(
                AZQuizRandomized,
                [
                    Player(agent, argparse.Namespace(num_simulations=0)),
                    npfl139.board_games.BoardGame.from_name(
                        "az_quiz_randomized"
                    ).player_from_name("simple_heuristic")(seed=args.seed),
                ],
                games=56,
                first_chosen=False,
                render=False,
                verbose=False,
            )

            print(
                f"Iteration {iteration}: {100*score:.1f}% (buffer: {len(replay_buffer)})",
                flush=True,
            )

            # Save best model

            if score > best_score:

                best_score = score

                agent.save(args.model_path)

                print(f"New best: {100*score:.1f}%")


class Player(npfl139.board_games.BoardGamePlayer[AZQuiz]):

    def __init__(self, agent: Agent, args: argparse.Namespace):

        self.agent = agent

        self.args = args

    def play(self, game: AZQuiz) -> int:

        if self.args.num_simulations == 0:

            # Direct policy prediction

            board_features = self.agent.board_features(game)

            board_tensor = np.expand_dims(board_features, axis=0)

            policy, _ = self.agent.predict(board_tensor)

            policy = policy[0]

        else:

            # MCTS without exploration

            policy = mcts(game, self.agent, self.args, explore=False)

        # Select best valid action

        valid_actions = game.valid_actions()

        return max(valid_actions, key=lambda a: policy[a])


def main(args: argparse.Namespace) -> Player:

    npfl139.startup(args.seed, args.threads)

    npfl139.global_keras_initializers()

    if args.recodex:

        agent = Agent.load(args.model_path, args)

    else:

        agent = train(args)

        agent.save(args.model_path)

    return Player(agent, args)


if __name__ == "__main__":

    main_args = parser.parse_args([] if "__file__" not in globals() else None)

    player = main(main_args)

    # Final evaluation

    npfl139.board_games.evaluate(
        AZQuizRandomized,
        [
            player,
            npfl139.board_games.BoardGame.from_name(
                "az_quiz_randomized"
            ).player_from_name("simple_heuristic")(seed=main_args.seed),
        ],
        games=560,
        first_chosen=False,
        render=False,
        verbose=True,
    )
