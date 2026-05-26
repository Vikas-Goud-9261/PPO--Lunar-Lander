import torch
import torch.nn as nn

class Actor_Critic(nn.Module):
    def __init__(self,state_size,action_size):

        super(Actor_Critic,self).__init__()

        self.actor=nn.Sequential(
            nn.Linear(state_size,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,action_size)
        )

        self.critic=nn.Sequential(
            nn.Linear(state_size,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )


    def forward(self,state):

        logits=self.actor(state)
        value=self.critic(state)

        return logits,value