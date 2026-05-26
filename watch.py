import torch
import gymnasium as gym
import numpy as np
from agent import Agent


def main():
    env=gym.make("LunarLander-v3",render_mode="human")
    state_size=env.observation_space.shape[0]
    action_size=env.action_space.n
    agent=Agent(state_size,action_size)

    agent.policy_old.load_state_dict(torch.load("smart lander pth-gae",map_location=torch.device('cpu')))
    agent.policy.eval()
    time_step=0
    update_every=2000

    for i in range(4):
        score=0
        state,info=env.reset()
        done=False

        while not done:
            time_step+=1

            action=agent.action(state,False)

            next_state,reward,done,truncated,info=env.step(action)

            is_terminal=truncated or done
            done=is_terminal
            score+=reward

            agent.rewards.append(reward)
            agent.is_terminals.append(is_terminal)

            state=next_state

            # if time_step % update_every==0:
            #     agent.learn()
        print(f"Episode :{i}  || Score :{score :.2f}")

    env.close()

if __name__=="__main__":
    main()
