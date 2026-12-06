import random
import gym
import numpy as np

#qlearning
env = gym.make('Taxi-v3')

alpha=1.0
gamma=0.95
epsilon=1.0

epsilon_decay=0.9995
min_epsilon=0.01

num_episodes=10000
max_steps=100

# 5x5=25 pos*5*4 = 500 states!
q_table = np.zeros((env.observation_space.n, env.action_space.n))

