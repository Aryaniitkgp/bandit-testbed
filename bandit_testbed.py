"""
Multi-Armed Bandit — Tabular RL / Monte Carlo Evaluation
=========================================================
Implements and compares 4 strategies on a k-armed testbed:
  1. Epsilon-Greedy
  2. UCB (Upper Confidence Bound)
  3. Optimistic Initial Values
  4. Gradient Bandit

Run: python multi_armed_bandit.py
Requires: numpy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────
# ENVIRONMENT: k-Armed Bandit Testbed
# ─────────────────────────────────────────────────────────────

class BanditEnv:
    """
    A k-armed bandit where each arm has a true value q*(a)
    drawn from N(0,1). Pulling arm 'a' gives reward ~ N(q*(a), 1).

    For non-stationary mode: true values do a random walk each step.
    """

    def __init__(self, k=10, nonstationary=False):
        self.k = k
        self.nonstationary = nonstationary
        self.reset()

    def reset(self):
        # True reward means for each arm — agent doesn't know these
        self.q_true = np.random.randn(self.k)
        self.optimal_arm = np.argmax(self.q_true)

    def step(self, action):
        """Pull arm 'action', get stochastic reward."""
        if self.nonstationary:
            # Random walk: true values drift each step
            self.q_true += np.random.randn(self.k) * 0.01
            self.optimal_arm = np.argmax(self.q_true)
        reward = np.random.randn() + self.q_true[action]
        return reward

    def is_optimal(self, action):
        return action == self.optimal_arm


# ─────────────────────────────────────────────────────────────
# STRATEGY 1: Epsilon-Greedy
# ─────────────────────────────────────────────────────────────

class EpsilonGreedy:
    """
    With probability epsilon → explore (random arm)
    With probability 1-epsilon → exploit (best known arm)

    Q(a) is updated using sample average (Monte Carlo mean):
      Q(a) ← Q(a) + (1/N(a)) * (R - Q(a))
    which is equivalent to the running average of all rewards from arm a.
    """

    def __init__(self, k, epsilon, initial_value=0.0):
        self.k = k
        self.epsilon = epsilon
        self.Q = np.full(k, initial_value, dtype=float)  # estimated values
        self.N = np.zeros(k, dtype=int)                  # pull counts

    def select_action(self):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.k)   # explore
        return np.argmax(self.Q)               # exploit

    def update(self, action, reward):
        self.N[action] += 1
        # Incremental MC update — equivalent to sample average
        self.Q[action] += (reward - self.Q[action]) / self.N[action]


# ─────────────────────────────────────────────────────────────
# STRATEGY 2: UCB (Upper Confidence Bound)
# ─────────────────────────────────────────────────────────────

class UCBAgent:
    """
    Selects arm with highest upper confidence bound:
      A = argmax [ Q(a) + c * sqrt( ln(t) / N(a) ) ]

    The second term is the 'uncertainty bonus' — arms pulled less
    often get a higher bonus, forcing systematic exploration.
    c controls the degree of exploration.
    """

    def __init__(self, k, c=2.0):
        self.k = k
        self.c = c
        self.Q = np.zeros(k)
        self.N = np.zeros(k)
        self.t = 0

    def select_action(self):
        self.t += 1
        # Pull each arm once first (N=0 would cause divide-by-zero)
        if self.t <= self.k:
            return self.t - 1
        ucb = self.Q + self.c * np.sqrt(np.log(self.t) / self.N)
        return np.argmax(ucb)

    def update(self, action, reward):
        self.N[action] += 1
        self.Q[action] += (reward - self.Q[action]) / self.N[action]


# ─────────────────────────────────────────────────────────────
# STRATEGY 3: Optimistic Initial Values
# ─────────────────────────────────────────────────────────────

class OptimisticGreedy:
    """
    Same as greedy (epsilon=0) but initialise Q(a) = +5 instead of 0.
    Since true rewards ~ N(0,1), initial estimates are wildly optimistic.
    This forces the agent to explore all arms early (they all disappoint),
    eventually converging to the true best arm.

    Works only for stationary problems — values set once at start.
    """

    def __init__(self, k, initial_value=5.0):
        self.k = k
        self.Q = np.full(k, initial_value, dtype=float)
        self.N = np.zeros(k, dtype=int)

    def select_action(self):
        return np.argmax(self.Q)   # pure greedy

    def update(self, action, reward):
        self.N[action] += 1
        self.Q[action] += (reward - self.Q[action]) / self.N[action]


# ─────────────────────────────────────────────────────────────
# STRATEGY 4: Gradient Bandit
# ─────────────────────────────────────────────────────────────

class GradientBandit:
    """
    Maintains a 'preference' H(a) for each arm (not value estimates).
    Action probabilities use softmax:
      pi(a) = exp(H(a)) / sum(exp(H(b)))

    After each reward, preferences are updated via gradient ascent:
      H(A) ← H(A) + alpha * (R - R_bar) * (1 - pi(A))   [chosen arm]
      H(a) ← H(a) - alpha * (R - R_bar) * pi(a)          [all others]

    R_bar is a running average reward baseline. If R > baseline,
    probability of chosen arm increases; if R < baseline, it decreases.
    """

    def __init__(self, k, alpha=0.1, use_baseline=True):
        self.k = k
        self.alpha = alpha
        self.use_baseline = use_baseline
        self.H = np.zeros(k)      # preferences
        self.R_bar = 0.0          # average reward baseline
        self.t = 0

    def _softmax(self):
        exp_H = np.exp(self.H - np.max(self.H))  # stable softmax
        return exp_H / exp_H.sum()

    def select_action(self):
        pi = self._softmax()
        return np.random.choice(self.k, p=pi)

    def update(self, action, reward):
        self.t += 1
        pi = self._softmax()
        baseline = self.R_bar if self.use_baseline else 0.0

        # Gradient update
        self.H[action] += self.alpha * (reward - baseline) * (1 - pi[action])
        mask = np.ones(self.k, dtype=bool)
        mask[action] = False
        self.H[mask] -= self.alpha * (reward - baseline) * pi[mask]

        # Update running average baseline
        self.R_bar += (reward - self.R_bar) / self.t


# ─────────────────────────────────────────────────────────────
# RUNNER: Simulate a single experiment
# ─────────────────────────────────────────────────────────────

def run_experiment(agent_fn, steps=1000, runs=500, nonstationary=False):
    """
    Averages results over 'runs' independent bandit problems.
    Each run: fresh environment + fresh agent.

    Returns:
      avg_rewards  shape (steps,) — mean reward at each step
      pct_optimal  shape (steps,) — % runs where optimal arm was chosen
    """
    rewards  = np.zeros((runs, steps))
    optimal  = np.zeros((runs, steps))

    for r in range(runs):
        env   = BanditEnv(k=10, nonstationary=nonstationary)
        agent = agent_fn()

        for t in range(steps):
            action        = agent.select_action()
            reward        = env.step(action)
            agent.update(action, reward)
            rewards[r, t] = reward
            optimal[r, t] = 1.0 if env.is_optimal(action) else 0.0

    return rewards.mean(axis=0), optimal.mean(axis=0) * 100


# ─────────────────────────────────────────────────────────────
# MAIN: Run all experiments and plot
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    STEPS = 1000
    RUNS  = 500   # increase to 2000 for smoother curves (slower)

    print("Running experiments... (this may take ~30 seconds)")

    # Define all agents
    agents = [
        ("ε-greedy  ε=0.00 (pure greedy)", lambda: EpsilonGreedy(10, epsilon=0.00)),
        ("ε-greedy  ε=0.01",               lambda: EpsilonGreedy(10, epsilon=0.01)),
        ("ε-greedy  ε=0.10",               lambda: EpsilonGreedy(10, epsilon=0.10)),
        ("UCB  c=2",                        lambda: UCBAgent(10, c=2.0)),
        ("Optimistic Init  Q₀=5",          lambda: OptimisticGreedy(10, initial_value=5.0)),
        ("Gradient Bandit  α=0.1",         lambda: GradientBandit(10, alpha=0.1)),
    ]

    colors = ["#e74c3c", "#e67e22", "#2ecc71", "#3498db", "#9b59b6", "#1abc9c"]
    results = []

    for name, agent_fn in agents:
        print(f"  → {name}")
        avg_r, pct_opt = run_experiment(agent_fn, steps=STEPS, runs=RUNS)
        results.append((name, avg_r, pct_opt))

    # ── Plot ────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    fig.suptitle("10-Armed Bandit Testbed — Strategy Comparison\n"
                 f"Averaged over {RUNS} runs × {STEPS} steps", fontsize=13, fontweight="bold")

    for i, (name, avg_r, pct_opt) in enumerate(results):
        axes[0].plot(avg_r,  color=colors[i], label=name, linewidth=1.5)
        axes[1].plot(pct_opt, color=colors[i], label=name, linewidth=1.5)

    axes[0].set_ylabel("Average Reward")
    axes[0].set_xlabel("Steps")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    axes[1].set_ylabel("% Optimal Action")
    axes[1].set_xlabel("Steps")
    axes[1].set_ylim(0, 100)
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("bandit_results.png", dpi=150, bbox_inches="tight")
    print("\nPlot saved to bandit_results.png")
    plt.show()

    # ── Non-stationary experiment ────────────────────────────
    print("\nRunning non-stationary experiment...")

    ns_agents = [
        ("ε-greedy  sample avg  (bad for nonstat)", lambda: EpsilonGreedy(10, epsilon=0.1)),
        ("ε-greedy  α=0.1  (constant step-size)",   lambda: _EpsilonGreedyConstAlpha(10, epsilon=0.1, alpha=0.1)),
    ]

    ns_results = []
    for name, agent_fn in ns_agents:
        print(f"  → {name}")
        avg_r, pct_opt = run_experiment(agent_fn, steps=STEPS, runs=RUNS, nonstationary=True)
        ns_results.append((name, avg_r, pct_opt))

    fig2, ax = plt.subplots(figsize=(10, 4))
    ax.set_title("Non-Stationary Bandit — Sample Average vs Constant Step-Size", fontweight="bold")
    for i, (name, avg_r, _) in enumerate(ns_results):
        ax.plot(avg_r, label=name, linewidth=1.8)
    ax.set_ylabel("Average Reward")
    ax.set_xlabel("Steps")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("bandit_nonstationary.png", dpi=150, bbox_inches="tight")
    print("Non-stationary plot saved to bandit_nonstationary.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# BONUS: Constant step-size epsilon-greedy for non-stationary
# ─────────────────────────────────────────────────────────────

class _EpsilonGreedyConstAlpha:
    """
    For non-stationary problems, replace sample average (1/N)
    with a fixed step-size alpha (e.g. 0.1).

    Update rule becomes:
      Q(a) ← Q(a) + alpha * (R - Q(a))

    This is an exponential recency-weighted average — recent
    rewards count more than old ones, which is what you want
    when the true values are drifting.
    """

    def __init__(self, k, epsilon, alpha=0.1):
        self.k = k
        self.epsilon = epsilon
        self.alpha = alpha          # fixed, not 1/N
        self.Q = np.zeros(k)

    def select_action(self):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.k)
        return np.argmax(self.Q)

    def update(self, action, reward):
        # Fixed alpha → exponential recency weighting
        self.Q[action] += self.alpha * (reward - self.Q[action])