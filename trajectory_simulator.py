import numpy as np

class SimpleGrid:
    def __init__(self):
        self.size = 5
        self.goal = (0, 4)
        self.penalty = (1, 4)
        self.walls = [(2, 2), (2, 3)]
        self.actions = [(-1, 0), (0, 1), (1, 0), (0, -1)] 
        
    def step(self, state, action_idx):
        if state == self.goal or state == self.penalty:
            return state, 0
            
        action = self.actions[action_idx]
        next_state = (state[0] + action[0], state[1] + action[1])
        
        if (next_state[0] < 0 or next_state[0] >= self.size or
            next_state[1] < 0 or next_state[1] >= self.size or
            next_state in self.walls):
            next_state = state 
            
        if next_state == self.goal:
            return next_state, 10
        elif next_state == self.penalty:
            return next_state, -10
        else:
            return next_state, -1

def generate_random_trajectory(env, start_state=(4, 0), max_steps=100):
    trajectory = []
    state = start_state
    
    for _ in range(max_steps):
        action_idx = np.random.randint(0, 4) 
        next_state, reward = env.step(state, action_idx)
        
        trajectory.append((state, action_idx, reward))
        state = next_state
        
        if state == env.goal or state == env.penalty:
            break
            
    return trajectory

def calculate_returns(trajectory, gamma):
    returns = []
    G = 0.0 
    
    for step in reversed(trajectory):
        state, action, reward = step
        
        G = reward + gamma * G
        
        returns.append((state, G))
        
    returns.reverse()
    return returns

if __name__ == "__main__":
    env = SimpleGrid()
    
    print("Generating random run...")
    timeline = []
    while len(timeline) == 0 or timeline[-1][2] not in [10, -10]:
        timeline = generate_random_trajectory(env)
        
    print(f"Run finished in {len(timeline)} steps.")
    print("-" * 40)
    
    returns_no_discount = calculate_returns(timeline, gamma=1.0)
    returns_high_discount = calculate_returns(timeline, gamma=0.5)
    
    print("Step | State  | Reward | Gt (Gamma=1.0) | Gt (Gamma=0.5)")
    print("-" * 55)
    
    for i in range(max(0, len(timeline) - 10), len(timeline)):
        state, action, reward = timeline[i]
        _, g_1 = returns_no_discount[i]
        _, g_05 = returns_high_discount[i]
        
        print(f"{i:4} | {str(state):6} | {reward:6} | {g_1:14.2f} | {g_05:14.2f}")