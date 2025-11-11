#!/usr/bin/env python3
import argparse
import collections
from typing import Callable

import gymnasium as gym
import numpy as np
import torch

import npfl139
npfl139.require_version("2425.5")

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")
parser.add_argument("--seed", default=None, type=int, help="Random seed.")
parser.add_argument("--threads", default=0, type=int, help="Maximum number of threads to use.")
parser.add_argument("--verify", default=False, action="store_true", help="Verify the loss computation")
# For these and any other arguments you add, ReCodEx will keep your default value.
parser.add_argument("--atoms", default=51, type=int, help="Number of atoms.")
parser.add_argument("--batch_size", default=32, type=int, help="Batch size.")
parser.add_argument("--epsilon", default=0.5, type=float, help="Exploration factor.")
parser.add_argument("--epsilon_final", default=0.01, type=float, help="Final exploration factor.")
parser.add_argument("--epsilon_final_at", default=100, type=int, help="Training episodes.")
parser.add_argument("--gamma", default=0.99, type=float, help="Discounting factor.")
parser.add_argument("--hidden_layer_size", default=64, type=int, help="Size of hidden layer.")
parser.add_argument("--learning_rate", default=0.001, type=float, help="Learning rate.")
parser.add_argument("--target_update_freq", default=10, type=int, help="Target update frequency.")


class Network:
    # Use GPU if available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(self, env: npfl139.EvaluationEnv, args: argparse.Namespace) -> None:
        # TODO: Create a suitable model and store it as `self._model`. The model
        # should compute `args.atoms` LOGITS for EACH ACTION given a state input, 
        # so for input of shape [batch_size, *env.observation_space.shape]`, 
        # the output should have the shape `[batch_size, env.action_space.n, args.atoms]`. 
        # The module `torch.nn.Unflatten` might come handy.
        input_size = int(np.prod(env.observation_space.shape)) # Flatten the input (state)
        self._model = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(input_size, args.hidden_layer_size),
            torch.nn.ReLU(),
            torch.nn.Linear(args.hidden_layer_size, env.action_space.n * args.atoms),
            # Unflatten layer reshapes the flat output into [batch_size, actions, atoms].
            torch.nn.Unflatten(1, (int(env.action_space.n), int(args.atoms)))
        )

        # Create `self._model.atoms` as uniform grid from 0 to 500 with `args.atoms` elements.
        # We create them as a buffer in `self._model` so they are automatically moved with `.to`.
        self._model.register_buffer("atoms", torch.linspace(0, 500, args.atoms))

        self._model.to(self.device)

        # Store the discount factor.
        self.gamma = args.gamma

        # TODO(q_network): Define a suitable optimizer from `torch.optim`.
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=args.learning_rate)

    @staticmethod
    def compute_loss(
        states_logits: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, dones: torch.Tensor,
        next_states_logits: torch.Tensor, atoms: torch.Tensor, gamma: float,
    ) -> torch.Tensor:
        # TODO: Implement the loss computation according to the C51 algorithm.
        # - The `states_logits` are current state logits of shape `[batch_size, actions, atoms]`.
        # - The `actions` are the integral actions taken in the states, of shape `[batch_size]`.
        # - The `rewards` are the rewards obtained after taking the actions, of shape `[batch_size]`.
        # - The `dones` are `torch.float32` indicating whether the episode ended, of shape `[batch_size]`.
        # - The `next_states_logits` are logits of the next states, of shape `[batch_size, actions, atoms]`.
        #   Because they should not be backpropagated through, use an appropriate `.detach()` call.
        # - The `atoms` are the atom values. Your implementation must handle any number of atoms. The
        #   `atoms[0]` is V_MIN (the minimum atom value), `atoms[-1]` is V_MAX (the maximum atom value),
        #   and use `atoms[1] - atoms[0]` as the distance between two consecutive atoms. You can
        #   assume that one of the atoms is always 0.
        # The resulting loss should be the mean of the cross-entropy losses of the individual batch examples.
        #
        # Your implementation most likely needs to be vectorized to pass ReCodEx time limits. Note that you
        # can add given values to a vector of (possibly repeating) tensor indices using `scatter_add_`.
        
        # 1) Setup and get shapes/constants
        batch_size, num_actions, num_atoms = states_logits.shape
        v_min, v_max = atoms[0], atoms[-1]
        delta_z = atoms[1] - atoms[0]

        # 2) Get predicted log-probs for taken actions
        #
        # Softmax over atoms for each action in the current state.
        log_probs = torch.log_softmax(states_logits, dim=2)
        # Index into only the actions that were actually taken (from the replay buffer), 
        # so we get a tensor with log-probabilities of selected actions taken in the states.
        log_probs = log_probs[torch.arange(batch_size), actions]  # [B, atoms]

        with torch.no_grad():
            # 3) Compute next state distribution using greedy action
            #
            # Softmax over atoms for each next-action in the next state.
            next_probs = torch.softmax(next_states_logits, dim=2)  # [B, A, atoms]
            # Compute expected value of each next-action’s distribution
            # Q(s,a)=∑_{z} ​p(z∣s,a)⋅z (z = atom)
            # atoms.view(1, 1, -1): [1, 1, atoms] so it can be broadcasted
            q_values = (next_probs * atoms.view(1, 1, -1)).sum(dim=2)  # [B, A]
            # Greedy action from next state
            best_actions = q_values.argmax(dim=1)  # [B]
            # Extract distribution over atoms for the greedy actions
            next_dist = next_probs[torch.arange(batch_size), best_actions]  # [B, atoms]

            # 4) Apply Bellman update to get new atom values
            # 
            # For each sample, apply the Bellman backup: T_z = r + γ(1−done)⋅z 
            Tz = rewards.unsqueeze(1) + gamma * (1 - dones.unsqueeze(1)) * atoms.view(1, -1)  # [B, atoms]
            Tz = Tz.clamp(v_min, v_max) # within the [v_min, v_max] range.

            # 5) Map Tz values (new atom values) back onto the atom grid/bins:
            # 
            # Compute fractional bin index: where (fractionally) each value in Tz would land on the atom support grid.
            # Es. Atom support: [0, 10, 20, 30, ..., 500]
            #     If Tz = 25, and delta_z = 10, then: b=(25−0)/10=2.5
            #     So value 25 lies halfway between atoms 2 and 3 (i.e. 20 and 30)
            b = (Tz - v_min) / delta_z
            l = b.floor().long() # lower bin index es. 2
            u = b.ceil().long() # upper bin index es. 3
            # indexes within [0, num_atoms - 1].
            l = l.clamp(0, num_atoms - 1)
            u = u.clamp(0, num_atoms - 1)

            # This initializes an empty [B, atoms] tensor to hold the projected distribution.
            proj_dist = torch.zeros_like(next_dist)

            # Handle edge case where l == u
            # no interpolation is needed, the full probability mass can go directly into one bin.
            eq_mask = (u == l)

            # 6) Split probability mass of new atoms (next_dist) into l and u atom bins based on how close b is to them.
            # 
            # This adds to the lower bin l: 
            #   - If l != u, weight is u - b (linear interpolation)
            #   - If l == u (== b), we want to place all probability mass into bin l, so:
            #                      eq_mask.float() becomes 1, ensuring full probability goes to bin l.
            proj_dist.scatter_add_(1, l, next_dist * ((u.float() - b) + eq_mask.float()))
            # This adds to the upper bin u: 
            #   - Only do this if l != u (that's what not(eq_mask) ensures)
            #   - Weight is b - l (linear interpolation)
            proj_dist.scatter_add_(1, u, next_dist * (b - l.float()) * (~eq_mask))

            # 7) Optional renormalization to correct floating-point drift (to ensure it sums to 1)
            proj_dist = proj_dist / proj_dist.sum(dim=1, keepdim=True)

        # 8) Cross-entropy loss: projected ditribution vs. predicted distribution
        loss = -torch.sum(proj_dist * log_probs, dim=1).mean()
        return loss


    # The training function defers the computation to the `compute_loss` method.
    #
    # The `npfl139.typed_torch_function` automatically converts input arguments
    # to PyTorch tensors of given type, and converts the result to a NumPy array.
    @npfl139.typed_torch_function(device, torch.float32, torch.int64, torch.float32, torch.float32, torch.float32)
    def train(self, states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, dones: torch.Tensor, next_states: torch.Tensor) -> None:
        self._model.train()
        # Pass all arguments to the `compute_loss` method.
        loss = self.compute_loss(self._model(states), actions, rewards, dones, self._model(next_states), self._model.atoms, self.gamma)
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()

    @npfl139.typed_torch_function(device, torch.float32)
    def predict(self, states: torch.Tensor) -> np.ndarray:
        self._model.eval()
        with torch.no_grad():
            # TODO: Return all predicted Q-values for the given states.
            logits = self._model(states) # [batch_size, actions, atoms]
            # Converts logits into probability distributions over atoms, per action
            probs = torch.softmax(logits, dim=2) # [batch_size, actions, atoms]
            # Compute expected value of each action’s distribution
            # Q(s,a)=∑_{z} ​p(z∣s,a)⋅z (z = atom)
            # atoms.view(1, 1, -1): [1, 1, atoms] so it can be broadcasted
            q_values = (probs * self._model.atoms.view(1, 1, -1)).sum(dim=2) # [batch_size, num_actions]
            return q_values.cpu().numpy()

    # If you want to use target network, the following method copies weights from
    # a given Network to the current one.
    def copy_weights_from(self, other: "Network") -> None:
        self._model.load_state_dict(other._model.state_dict())


def main(env: npfl139.EvaluationEnv, args: argparse.Namespace) -> Callable | None:
    # Set the random seed and the number of threads.
    npfl139.startup(args.seed, args.threads)
    npfl139.global_keras_initializers()  # Use Keras-style Xavier parameter initialization.

    # When the `args.verify` is set, just return the loss computation function for validation.
    if args.verify:
        return Network.compute_loss

    # Construct the network
    network = Network(env, args)

    # Replay memory; the `max_length` parameter can be passed to limit its size.
    replay_buffer = npfl139.ReplayBuffer()
    Transition = collections.namedtuple("Transition", ["state", "action", "reward", "done", "next_state"])

    epsilon = args.epsilon
    i = 0
    while i < args.epsilon_final_at + 50:
        # Perform episode
        state, done = env.reset()[0], False
        while not done:
            # TODO(q_network): Choose an action.
            # You can compute the q_values of a given state by
            #   q_values = network.predict(state[np.newaxis])[0]
            q_values = network.predict(state[np.newaxis])[0]  # [actions]
            if np.random.rand() < epsilon:
                action = np.random.randint(len(q_values))
            else:
                action = np.argmax(q_values)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Append state, action, reward, done and next_state to replay_buffer
            replay_buffer.append(Transition(state, action, reward, done, next_state))

            # TODO: If the `replay_buffer` is large enough, perform training by
            # sampling a batch of `args.batch_size` uniformly randomly chosen transitions
            # and calling `network.train(states, actions, rewards, dones, next_states)`.

            if len(replay_buffer) >= args.batch_size:
                batch = replay_buffer.sample(args.batch_size)
                states = np.array([t.state for t in batch])
                actions = np.array([t.action for t in batch])
                rewards = np.array([t.reward for t in batch])
                dones = np.array([t.done for t in batch])
                next_states = np.array([t.next_state for t in batch])
                network.train(states, actions, rewards, dones, next_states)

            state = next_state

        i += 1
        if args.epsilon_final_at:
            epsilon = np.interp(env.episode + 1, [0, args.epsilon_final_at], [args.epsilon, args.epsilon_final])

    # Final evaluation
    while True:
        state, done = env.reset(start_evaluation=True)[0], False
        while not done:
            # TODO(q_network): Choose (greedy) action
            action = np.argmax(network.predict(state[np.newaxis])[0])
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated





if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)

    # Create the environment
    main_env = npfl139.EvaluationEnv(gym.make("CartPole-v1"), main_args.seed, main_args.render_each)

    result = main(main_env, main_args)
    if main_args.verify:
        np.testing.assert_allclose(result(
            states_logits=torch.tensor([[[-1.5, 1.2, -1.2], [-0.0, -1.8, -0.1]],
                                        [[-0.2, -0.3, 1.3], [0.5, -1.1, -0.7]],
                                        [[-0.1, 1.9, -0.0], [-0.3, -1.1, -0.1]]]),
            actions=torch.tensor([0, 1, 0]),
            rewards=torch.tensor([0.5, -0.2, 0.7]), dones=torch.tensor([1., 0., 0.]),
            next_states_logits=torch.tensor([[[1.1, 0.2, 0.3], [0.3, 1.1, 1.3]],
                                             [[-0.4, -0.5, -0.6], [2.0, 1.2, 0.4]],
                                             [[-0.3, -0.9, 2.3], [0.7, 0.7, -0.3]]]),
            atoms=torch.tensor([-2., -1., 0.]),
            gamma=0.3).numpy(force=True), 2.170941, atol=1e-5)

        np.testing.assert_allclose(result(
            states_logits=torch.tensor([[[0.1, 1.4, -0.5, -0.8], [0.3, -0.0, -0.2, -0.2]],
                                        [[1.2, -0.8, -1.4, -1.5], [0.1, -0.6, -2.1, -0.3]]]),
            actions=torch.tensor([0, 1]),
            rewards=torch.tensor([0.5, 0.6]), dones=torch.tensor([0., 0.]),
            next_states_logits=torch.tensor([[[0.8, 1.2, -1.2, 0.7], [0.3, 0.4, -1.2, 0.4]],
                                             [[-0.2, 1.0, -1.5, 0.2], [0.2, 0.5, 0.4, -0.9]]]),
            atoms=torch.tensor([-3., 0., 3., 6.]),
            gamma=0.2).numpy(force=True), 1.43398, atol=1e-5)
