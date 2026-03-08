alpha=int(input("enter the probability for alpha:(1-99)"))/100
beta=int(input("enter the probability for beta:(1-99)"))/100

r_search=int(input("enter the reward for searching:"))
r_wait=int(input("enter the reward for waiting:"))
r_rescue=int(input("enter the reward for rescue:"))

mdp={
    'high':{
        'search':[(alpha,'high',r_search),(1-alpha,'low',r_search)],
        'wait':[1,'high',r_wait]

    },
    'low':{
        'search': [(beta,'low',r_search),(1-beta,'high',r_rescue)],
        'wait': [(1,'low',r_wait)],
        'recharge':[(1,'high',0)]
    }
}

def expected_reward(state,action):
    outcome=mdp[state][action]

    reward_out=0
    for prob,next_state,rew in outcome:
        reward_out+=(prob*rew)
    return reward_out

if __name__=="__main__":
    print(f"reward(high,search)={expected_reward('high','search'):.2f}")
    print(f"reward(low,search)={expected_reward('low','search'):.2f}")
    print(f"reward(low,recharge)={expected_reward('low','recharge'):.2f}")