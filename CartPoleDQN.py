import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import random 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

class Net(nn.Module):
    def __init__(self,input_size, hidden_size, final_size):
        super(Net, self).__init__()
        self.h = nn.Linear(input_size,hidden_size)
        self.a = nn.Linear(hidden_size,final_size)
        self.act = nn.ReLU()
    def forward(self,x):
        x = self.h(x)
        x = self.act(x)
        x = self.a(x)
        return x

buffer = []
env = gym.make("CartPole-v1")
n_actions = env.action_space.n
n_states = env.observation_space._shape[0]
#import code
#code.interact(local=locals())

def batch(size=64):
    n = len(buffer)
    if n<size:
        yield buffer
    else:
        i=0
        while n>0:
            yield buffer[i*size:(i+1)*size]
            n-=size
            i+=1


DQN = Net(n_states,64,n_actions).to(device)
optim = torch.optim.Adam(DQN.parameters())
loss = nn.MSELoss()
gamma = 0.99

def replay(state,nextState,reward,action,done):
    buffer.append([state,nextState,reward,action,int(done)])

    for n in range(2):
        for b in batch():
            #import code
            #code.interact(local=locals())
            i = torch.tensor(np.array([k[0] for k in b]),dtype=torch.float32).to(device)
            nS = torch.tensor(np.array([k[1] for k in b]),dtype=torch.float32).to(device)
            r = torch.tensor(np.array([k[2] for k in b]),dtype=torch.float32).to(device)
            a = torch.tensor(np.array([k[3] for k in b]),dtype=torch.int64).to(device)
            d = torch.tensor(np.array([k[4] for k in b]),dtype=torch.float32).to(device)
            y = DQN(i)
            y = y.gather(1, a.unsqueeze(1)).squeeze(1)
            ny = DQN(nS)
            
            #import code
            #code.interact(local=locals())
            labels = r + (1-d)*gamma*torch.max(ny,axis=1).values
            
            l = loss(y,labels)
            #print(f"loss: {l}")
            optim.zero_grad()
            l.backward()
            
            optim.step()
            
            
epsilon = 1
max_tr=0
for n in range(2000):
    state,_ = env.reset()
    done = False
    tr=0
    while not done:
        if random.random()>epsilon:
            action = env.action_space.sample()
        else:
            #print(state,type(state))
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            #import code
            #code.interact(local=locals())
            action = torch.argmax(DQN(state_tensor)).item()
            #action = torch.argmax(DQN(torch.tensor(state))) 
        nextState,reward,terminated,truncated,info = env.step(action)
        tr+=reward
        done = terminated or truncated
        replay(state,nextState,reward,action,done)
        state = nextState
    print(f"Episode {n}: epsilon {epsilon}: total_reward: {tr} max_reward: {max_tr}")
    if tr>max_tr:
        torch.save(DQN.state_dict(),"model_DQN_weights.pth")
        max_tr=tr
    if n%10==0:
        epsilon=0.9*epsilon
        epsilon = max(0.1,epsilon)
