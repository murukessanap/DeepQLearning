import gymnasium as gym
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

env = gym.make("CartPole-v1", render_mode="human")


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
    
DQN = Net(4,64,2).to(device)
DQN.load_state_dict(torch.load("model_DQN_weights.pth"))
DQN.eval()


for n in range(10):
    state,_ = env.reset()
    done = False
    tr=0
    while not done:
        #print(state,type(state))
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
        #import code
        #code.interact(local=locals())
        action = torch.argmax(DQN(state_tensor)).item()
        #action = torch.argmax(DQN(torch.tensor(state))) 
        nextState,reward,terminated,truncated,info = env.step(action)
        tr+=reward
        done = terminated or truncated
        state = nextState
    print(f"Episode {n}: total_reward: {tr}")
    
