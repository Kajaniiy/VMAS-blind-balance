import torch, vmas
from blind_balance import Scenario

E, p, k = 2000, 0.05, 10
env = vmas.make_env(scenario=Scenario(), num_envs=E, device="cuda",
                    continuous_actions=True, max_steps=100,
                    n_agents=4, blind_p=p, blind_k=k)
obs = env.reset()
rows = []
for t in range(99):
    obs, rew, done, info = env.step([torch.zeros(E, 2, device="cuda") for _ in range(4)])
    rows.append(torch.stack([(o == 0).all(-1) for o in obs]))   # [agents, E]
b = torch.stack(rows)                                           # [T, agents, E]

print("max agents blind at once:", b.sum(1).max().item(), "(want 1)")
print("share of steps with a blind agent:", round(b.any(1).float().mean().item(), 3),
      "| expected about", round(k * p / (1 + k * p), 3))
print("env 0 pattern:", "".join("B" if x else "." for x in b[:, :, 0].any(1)))