from random import random

import flappy_bird_gymnasium
import gymnasium as gym
import torch
from dqn import DQN
from experience_replay import ReplayMemory 
import itertools
import yaml
import torch
import torch.nn as nn
import torch.optim as optim


if torch.backend.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu" 

class Agent:

    def __init__(self , param_set):
        self.param_set = param_set

        with open("parameters.yaml", "r") as f:
           all_param_set = yaml.safe_load(f)
           params = all_param_set[param_set]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]


        self.epsilon_init= params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]

        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]
        
        self.loss_fn = nn.MSELoss()
        self.optimizer = None

    def run(self , is_training= True, render=False):
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None, use_lidar=True)

        num_states=env.observation_space.shape[0]#input dim
        num_actions=env.action_space.n#output dim

        policy_dqn = DQN(num_states, num_actions).to(device)
 

        if is_training:
            memory = ReplayMemory(maxlen=10000)
            epsilon = self.epsilon_init

            target_dqn = DQN(num_states, num_actions).to(device)
            #copy the wt & bias  vals from policy to target
            target_dqn.load_state_dict(policy_dqn.state_dict())

            steps = 0

            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)
     
        for episode in itertools.count():

            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float) , device= device

            episode_rewards = 0
            terminated = False

            while not terminated:
                if is_training:
                    if random.random() < epsilon:
                        action = env.action_space.sample() #explore
                        action = torch.tensor(action, dtype=torch.long, device=device)
                    else:
                       with torch.nograd():
                           action = policy_dqn(state.unsqueeze(dim=0)).squeeze_().argmax() #exploit
                      

     
                next_state, reward, terminated, _, info = env.step(action.item)

                #create tensors
                reward = torch.tensor(reward, dtype=torch.float, device=device)
                next_state = torch.tensor(next_state, dtype=torch.float, device=device)
                
                if is_training:
                   memory.append((state, action, reward, next_state, terminated))
                   steps += 1

                state = next_state
                episode_reward += reward

        print(f"for episode {episode+1} , total reward is {episode_reward} & epsilon is {epsilon}")  

        if is_training:
            #epsilon decay
            epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

        if is_training and len(memory) >= self.mini_batch_size:
            #get sample
           mini_batch = memory.sample(self.mini_batch_size)

        optimize(mini_batch, policy_dqn, target_dqn)

        #sync the network
        if steps > self.network_sync_rate:
            target_dqn.load_state_dict(policy_dqn.state_dict())
            steps = 0

    def optimize(self, mini_batch , policy_dqn , target_dqn):
        #get experience => 
        state, action,reward, next_state, terminations = zip(*mini_batch)

        state = torch.stack(state)
        action = torch.stack(action)
        next_state = torch.stack(next_state)
        reward = torch.stack(reward)
        terminations = torch.tensor(terminations).float().to(device) 

        #calculate target Q-values - if terminations= true => zero
        with torch.no_grad():
            target_q_values = reward + (1 - terminations) * self.gamma * target_dqn(next_state).max(dim=1)[0]

        #calculate Y_pred i.e Q-values from current policy
        current_q_values = policy_dqn(state).gather(dim=1, index=action.unsqueeze(dim=1)).squeeze()

        #compute loss
        loss = self.loss_fn(current_q_values, target_q_values)  
          
        #optimize model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


if __name__ == "__main__":
    #parse command line inputs
    parser = argparse.ArgumentParser(description="train or test model")
    parser.add_argument('hyperparameters', help='')
    parser.add_argument('--train', help='train mode' , action='store_true')
    args = parser.parse_args()

    dql = Agent(args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True)    
