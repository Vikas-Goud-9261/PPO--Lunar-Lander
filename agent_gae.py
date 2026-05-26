import torch
import numpy as np
import torch.nn as nn
from torch.distributions import Categorical
import torch.optim as optim
from model import Actor_Critic
import torch.nn.functional as F

lr=3e-4
gamma=0.99
eps_clip=0.2
K_epochs=4
c1=0.5
lam=0.95

class Agent:
    def __init__(self,state_size,action_size):
        self.state_size=state_size
        self.action_size=action_size
        self.c2=0.01

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy=Actor_Critic(state_size,action_size).to(self.device)
        self.policy_old=Actor_Critic(state_size,action_size).to(self.device)


        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer=optim.Adam(self.policy.parameters(),lr=lr)

        self.states=[]
        self.actions=[]
        self.log_probs=[]
        self.rewards=[]
        self.is_terminals=[]

    def clear_buffer(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.is_terminals.clear()

    def action(self,state,is_training=True):
        state_tensor=torch.FloatTensor(state).to(self.device)

        with torch.no_grad():
            logits,value=self.policy_old(state_tensor)

            if is_training:
                dist=Categorical(logits=logits)
                action=dist.sample()
                log_prob=dist.log_prob(action)
            else:
                action=torch.argmax(logits,dim=-1)
                return action.item()

        self.states.append(state_tensor)
        self.actions.append(action)
        self.log_probs.append(log_prob)

        return action.item()
    
    def learn(self):
        old_states=torch.stack(self.states).detach().to(self.device)
        old_actions=torch.stack(self.actions).detach().to(self.device)
        old_log_probs=torch.stack(self.log_probs).detach().to(self.device)

        with torch.no_grad():
            _,state_values=self.policy_old(old_states)
            state_values=torch.squeeze(state_values)

        gae=0
        advantages=[]

        for i in reversed(range(len(self.rewards))):
            is_terminal=self.is_terminals[i]

            if is_terminal or i==len(self.rewards)-1:
                next_value=0
                gae=0
            else:
                next_value=state_values[i+1]

            delta=self.rewards[i] + (gamma*next_value) -state_values[i]
            gae=delta + (gamma*lam*gae)

            advantages.insert(0,gae)

        advantages=torch.FloatTensor(advantages).to(self.device)

        returns=advantages+state_values

        advantages=(advantages -advantages.mean())/(advantages.std() + 1e-7)
        # returns=(returns - returns.mean()) / (returns.std() + 1e-7)
        returns = returns.view(-1)
        old_log_probs = old_log_probs.view(-1)
        old_actions = old_actions.view(-1)
        advantages = advantages.view(-1)

        for i in range(K_epochs):
            logits ,current_state_values=self.policy(old_states)
            dist=Categorical(logits=logits)

            new_log_probs=dist.log_prob(old_actions)

            entropy=dist.entropy()

            current_state_values=torch.squeeze(current_state_values)

            ratios=torch.exp(new_log_probs -old_log_probs)

            surr1=ratios*advantages
            surr2=torch.clamp(ratios,1-eps_clip,1+eps_clip)*advantages

            loss_clip=-torch.min(surr1,surr2).mean()
            loss_vf=F.mse_loss(current_state_values,returns)
            loss_e=-entropy.mean()

            final_loss=loss_clip +(c1*loss_vf) +(self.c2*loss_e)

            self.optimizer.zero_grad()
            final_loss.backward()
            self.optimizer.step()

        self.c2=max(0.001,self.c2*0.995)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.clear_buffer()


