import random
import gymnasium as gym
import numpy as np

#qlearning
env = gym.make('Taxi-v4')

alpha=1.0
gamma=0.95
epsilon=1.0

epsilon_decay=0.9995
min_epsilon=0.01

num_episodes=10000
max_steps=100

# 5x5=25 pos*5*4 = 500 states!
q_table = np.zeros((env.observation_space.n, env.action_space.n))

def choose_action(state):
    if random.uniform(0, 1)<epsilon:
        return env.action_space.sample()
    else:#max q_value
        return np.argmax(q_table[state, :])
    
for episode in range(num_episodes):
    state, _ = env.reset()
    
    done=False
    for step in range(max_steps):
        action = choose_action(state)
        
        nx_state, reward, done, truncated, info = env.step(action)
        old_value = q_table[state, action]
        nx_max = np.max(q_table[nx_state, :])
        
        q_table[state, action] = (1-alpha)*old_value+alpha*(reward+gamma*nx_max)
        state=nx_state
        
        if done or truncated: break
        
    epsilon=max(min_epsilon, epsilon*epsilon_decay)
    
env = gym.make('Taxi-v4', render_mode='human')
for ep in range(5):
    state, _  = env.reset()
    
    done=False
    print("Episode", ep)
    for step in range(max_steps):
        env.render()
        action = np.argmax(q_table[state, :])
        nx_state, reward, done, truncated, info = env.step(action)
        state=nx_state
        
        if done or truncated:
            env.render()
            print("Finished episode ", ep, "with reward ", reward)
            break
        
env.close()