import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class GridWorld:
    def __init__(self, size=5):
        self.size = size
        self.goal = (0, size - 1)      # Top-Right corner
        self.penalty = (1, size - 1)   # Just below the goal
        self.walls = [(2, 2), (2, 3)]  # Physical barriers
        
        # Actions: 0:Up, 1:Right, 2:Down, 3:Left
        self.actions = [(-1, 0), (0, 1), (1, 0), (0, -1)] 
        
    def is_terminal(self, state):
        return state == self.goal or state == self.penalty
        
    def step(self, state, action_idx):
        if self.is_terminal(state):
            return state, 0
            
        action = self.actions[action_idx]
        next_state = (state[0] + action[0], state[1] + action[1])
        
        # Check if hitting boundaries or walls
        if (next_state[0] < 0 or next_state[0] >= self.size or
            next_state[1] < 0 or next_state[1] >= self.size or
            next_state in self.walls):
            next_state = state # Bounce back to original square
            
        # Calculate Reward
        if next_state == self.goal:
            reward = 10
        elif next_state == self.penalty:
            reward = -10
        else:
            reward = -1 # Penalty for taking a step
            
        return next_state, reward

def value_iteration(env, gamma=0.9, theta=1e-4):
    """Sweeps the grid taking the max action value until convergence."""
    V = np.zeros((env.size, env.size))
    
    while True:
        delta = 0
        for i in range(env.size):
            for j in range(env.size):
                state = (i, j)
                if env.is_terminal(state) or state in env.walls:
                    continue
                    
                v_old = V[state]
                action_values = []
                
                # Check all 4 directions
                for a in range(4):
                    next_state, reward = env.step(state, a)
                    action_values.append(reward + gamma * V[next_state])
                    
                V[state] = max(action_values) # The greedy update
                delta = max(delta, abs(v_old - V[state]))
                
        if delta < theta:
            break # The values have converged
            
    return V

def extract_policy(env, V, gamma=0.9):
    """Finds the best directional arrow based on the final V-table."""
    policy = np.zeros((env.size, env.size), dtype=int)
    
    for i in range(env.size):
        for j in range(env.size):
            state = (i, j)
            if env.is_terminal(state) or state in env.walls:
                continue
                
            action_values = []
            for a in range(4):
                next_state, reward = env.step(state, a)
                action_values.append(reward + gamma * V[next_state])
                
            policy[state] = np.argmax(action_values)
            
    return policy

def visualize(env, V, policy):
    """Renders the heatmap and quiver plot."""
    plt.figure(figsize=(8, 6))
    
    # Mask walls for visual clarity
    mask = np.zeros_like(V, dtype=bool)
    for wall in env.walls:
        mask[wall] = True
    
    sns.heatmap(V, annot=True, fmt=".1f", cmap="coolwarm", mask=mask, 
                cbar_kws={'label': 'State Value (V)'}, square=True)

    # Plot policy arrows
    # U (horizontal) and V_dir (vertical) dictate arrow direction
    U = np.zeros_like(V)
    V_dir = np.zeros_like(V)
    
    for i in range(env.size):
        for j in range(env.size):
            if env.is_terminal((i, j)) or (i, j) in env.walls:
                continue
                
            action = policy[i, j]
            if action == 0:   # Up
                V_dir[i, j] = 1 
            elif action == 1: # Right
                U[i, j] = 1
            elif action == 2: # Down
                V_dir[i, j] = -1
            elif action == 3: # Left
                U[i, j] = -1

    # Add quiver plot
    X, Y = np.meshgrid(np.arange(env.size) + 0.5, np.arange(env.size) + 0.5)
    plt.quiver(X, Y, U, V_dir, color='black', scale=15, width=0.005)

    plt.title(f"GridWorld Value Iteration ($\gamma=0.9$)")
    plt.show()

# --- Run the Engine ---
if __name__ == "__main__":
    env = GridWorld(size=5)
    
    print("Running Value Iteration...")
    V_optimal = value_iteration(env, gamma=0.9)
    
    print("Extracting Optimal Policy...")
    optimal_policy = extract_policy(env, V_optimal, gamma=0.9)
    
    print("Rendering...")
    visualize(env, V_optimal, optimal_policy)