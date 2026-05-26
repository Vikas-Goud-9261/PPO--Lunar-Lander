import torch
import gymnasium as gym
import numpy as np
from agent import Agent


def main():
    env=gym.make("LunarLander-v3")
    state_size=env.observation_space.shape[0]
    action_size=env.action_space.n
    agent=Agent(state_size,action_size)
    time_step=0
    update_every=2000
    best_score=0

    for i in range(10000):
        score=0
        state,info=env.reset()
        done=False

        while not done:
            time_step+=1

            action=agent.action(state)

            next_state,reward,done,truncated,info=env.step(action)

            is_terminal=truncated or done
            done=is_terminal
            score+=reward

            agent.rewards.append(reward)
            agent.is_terminals.append(is_terminal)

            state=next_state

            if time_step % update_every==0:
                agent.learn()
        if i%10==0:
            print(f"Episode :{i}  || Score :{score :.2f}")
        
        if score>best_score and i>6000:
            torch.save(agent.policy.state_dict(), 'smart lander pth-gae')
            best_score=score
    print(f"Best score :{best_score}")
    env.close()

if __name__=="__main__":
    main()
