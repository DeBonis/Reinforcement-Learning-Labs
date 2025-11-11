#!/usr/bin/env python3
import argparse
import gymnasium as gym
import numpy as np
import npfl139

npfl139.require_version("2425.8")

parser = argparse.ArgumentParser()
parser.add_argument("--alpha", default=0.1, type=float, help="Learning rate alpha.")
parser.add_argument("--episodes", default=50, type=int, help="Training episodes.")
parser.add_argument("--epsilon", default=0.1, type=float, help="Exploration epsilon factor.")
parser.add_argument("--gamma", default=0.99, type=float, help="Discount factor gamma.")
parser.add_argument("--n", default=8, type=int, help="Use n-step method.")
parser.add_argument("--off_policy", default=True, action="store_true", help="Off-policy (less exploratory target)")
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--trace_lambda", default=0.6, type=float, help="Trace factor lambda, if any.")
parser.add_argument("--vtrace_clip", default=1, type=float, help="V-Trace clip rho and c, if any.")

def argmax_with_tolerance(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x)
    return np.argmax(x + 1e-6 >= np.max(x, axis=axis, keepdims=True), axis=axis)

def create_env(args: argparse.Namespace, report_each: int = 100, **kwargs) -> tuple:
    env = npfl139.EvaluationEnv(gym.make("Taxi-v3"), seed=args.seed, report_each=report_each, **kwargs)
    R, D, N = [
        np.array([
            [env.unwrapped.P[s][a][0][i] for a in range(env.action_space.n)]
            for s in range(env.observation_space.n)
        ]) for i in [2, 3, 1]
    ]
    return env, R, D, N

def main(args: argparse.Namespace) -> np.ndarray:
    env, R, D, N = create_env(args)
    generator = np.random.RandomState(args.seed)

    V = np.zeros(env.observation_space.n)

    def compute_target_policy(V: np.ndarray) -> np.ndarray:
        epsilon = args.epsilon / 3 if args.off_policy else args.epsilon
        greedy_policy = np.eye(env.action_space.n)[argmax_with_tolerance(R + (1 - D) * args.gamma * V[N])]
        return (1 - epsilon) * greedy_policy + epsilon / env.action_space.n * np.ones_like(greedy_policy)

    for _ in range(args.episodes):
        state, done = env.reset()[0], False
        trajectory = []

        while not done:
            # Compute best action and action probability for behavior policy
            best_action = argmax_with_tolerance(R[state] + (1 - D[state]) * args.gamma * V[N[state]])
            action = best_action if generator.uniform() >= args.epsilon else env.action_space.sample()
            action_prob = args.epsilon / env.action_space.n + (1 - args.epsilon) * (action == best_action)

            # Take action, observe next state
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            trajectory.append((state, action, reward, action_prob, next_state, done))

            # Process trajectory when it's long enough or the episode ends
            if len(trajectory) >= args.n or done:
                while trajectory and (done or len(trajectory) >= args.n):
                    n = min(args.n, len(trajectory))
                    s_0, a_0, _, mu_0, _, _ = trajectory[0]

                    # Calculate the n-step return G
                    G = 0.0
                    for i in range(n):
                        if i >= len(trajectory):
                            break
                        _, _, r_i, _, _, _ = trajectory[i]
                        G += (args.gamma ** i) * r_i
                    
                    if n - 1 < len(trajectory) and not trajectory[n - 1][5]:  # if not done
                        s_boot = trajectory[n - 1][4]
                        G += (args.gamma ** n) * V[s_boot]

                    # If trace_lambda is provided, use eligibility traces
                    if args.trace_lambda is not None and args.vtrace_clip is None:
                        lambda_return = 0.0
                        total_weight = 0.0
                        
                        for m in range(1, n + 1):
                            if m > len(trajectory):
                                break
                                
                            m_return = 0.0
                            for i in range(m):
                                if i >= len(trajectory):
                                    break
                                _, _, r_i, _, _, _ = trajectory[i]
                                m_return += (args.gamma ** i) * r_i
                            
                            if m - 1 < len(trajectory) and not trajectory[m - 1][5]:
                                s_boot = trajectory[m - 1][4]
                                m_return += (args.gamma ** m) * V[s_boot]
                            
                            # Weight for this m-step return
                            if m < n:
                                weight = (1 - args.trace_lambda) * (args.trace_lambda ** (m - 1))
                            else:
                                weight = args.trace_lambda ** (n - 1)
                                
                            lambda_return += weight * m_return
                            total_weight += weight
                        
                        G = lambda_return / total_weight

                    # Update V for off-policy
                    if args.off_policy:
                        pi = compute_target_policy(V)  # target policy
                        
                        if args.vtrace_clip is not None:
                            # V-trace implementation (based on slide 30)
                            # When both vtrace_clip and trace_lambda are specified, 
                            # use V-trace with lambdas as traces
                            v_trace = V[s_0]
                            
                            for i in range(min(n, len(trajectory))):
                                s_i, a_i, r_i, mu_i, s_next_i, done_i = trajectory[i]
                                pi_ai = pi[s_i, a_i]
                                
                                # Calculate delta_i (TD error)
                                if not done_i:
                                    delta_i = r_i + args.gamma * V[s_next_i] - V[s_i]
                                else:
                                    delta_i = r_i - V[s_i]
                                
                                # Truncated importance sampling ratio for current step
                                rho_i = min(args.vtrace_clip, pi_ai / mu_i)
                                
                                # Product of truncated c's for previous steps
                                prod_c = 1.0
                                for j in range(i):
                                    s_j, a_j, _, mu_j, _, _ = trajectory[j]
                                    pi_aj = pi[s_j, a_j]
                                    c_j = min(args.vtrace_clip, pi_aj / mu_j)
                                    # When trace_lambda is provided, include it in the product
                                    if args.trace_lambda is not None:
                                        c_j *= args.trace_lambda
                                    prod_c *= c_j
                                
                                # Add to V-trace return
                                v_trace += (args.gamma ** i) * prod_c * rho_i * delta_i
                            
                            V[s_0] += args.alpha * (v_trace - V[s_0])
                            
                        elif args.trace_lambda is not None:
                            # Off-policy lambda return with control variates
                            # G^{λ,CV} = V(S_t) + sum_{i=0}^{n-1} γ^i λ^i ρ_{t:t+i} δ_{t+i}
                            
                            cv_return = V[s_0]
                            
                            for i in range(min(n, len(trajectory))):
                                s_i, a_i, r_i, mu_i, s_next_i, done_i = trajectory[i]
                                
                                # Calculate importance sampling ratio for this step
                                pi_ai = pi[s_i, a_i]
                                rho_i = pi_ai / mu_i
                                
                                # Calculate TD error
                                if not done_i:
                                    delta_i = r_i + args.gamma * V[s_next_i] - V[s_i]
                                else:
                                    delta_i = r_i - V[s_i]
                                
                                # Apply trace coefficient and add to return
                                cv_return += (args.gamma ** i) * (args.trace_lambda ** i) * rho_i * delta_i
                            
                            V[s_0] += args.alpha * (cv_return - V[s_0])
                            
                        else:
                            # Standard off-policy with control variates (slide 11)
                            # G^CV = V(S_t) + sum_{i=0}^{n-1} γ^i ρ_{t:t+i} δ_{t+i}
                            
                            cv_return = V[s_0]
                            
                            for i in range(min(n, len(trajectory))):
                                s_i, a_i, r_i, mu_i, s_next_i, done_i = trajectory[i]
                                
                                # Calculate cumulative importance sampling ratio up to step i
                                rho_prod = 1.0
                                for j in range(i + 1):
                                    s_j, a_j, _, mu_j, _, _ = trajectory[j]
                                    pi_aj = pi[s_j, a_j]
                                    rho_j = pi_aj / mu_j
                                    rho_prod *= rho_j
                                
                                # Calculate TD error
                                if not done_i:
                                    delta_i = r_i + args.gamma * V[s_next_i] - V[s_i]
                                else:
                                    delta_i = r_i - V[s_i]
                                
                                # Add to control variate return
                                cv_return += (args.gamma ** i) * rho_prod * delta_i
                            
                            V[s_0] += args.alpha * (cv_return - V[s_0])
                    else:
                        # Standard TD update
                        V[s_0] += args.alpha * (G - V[s_0])

                    trajectory.pop(0)
            
            state = next_state

    return V


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    V = main(main_args)

    env, R, D, N = create_env(main_args, report_each=0, evaluate_for=1000)
    while True:
        state, done = env.reset(start_evaluation=True)[0], False
        while not done:
            action = argmax_with_tolerance(R[state] + (1 - D[state]) * main_args.gamma * V[N[state]])
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated