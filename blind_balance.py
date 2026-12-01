import torch
from vmas.scenarios.balance import Scenario as BalanceScenario


class Scenario(BalanceScenario):
    """Balance with transient 'blind' events: for blind_k steps, one randomly
    chosen agent's whole observation is replaced by zeros. Its actions still apply."""

    def make_world(self, batch_dim, device, **kwargs):
        # pop our kwargs first: VMAS raises on unused kwargs
        self.blind_p = float(kwargs.pop("blind_p", 0.0))
        self.blind_k = int(kwargs.pop("blind_k", 10))
        world = super().make_world(batch_dim, device, **kwargs)
        self.n_agents_blind = len(world.agents)
        self.blind_left = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.blind_who = torch.zeros(batch_dim, dtype=torch.long, device=device)
        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        if env_index is None:
            self.blind_left[:] = 0
        else:
            self.blind_left[env_index] = 0

    def post_step(self):
        super().post_step()
        idle = self.blind_left == 0                      # no event active before this step
        self.blind_left = (self.blind_left - 1).clamp(min=0)
        start = idle & (torch.rand(self.blind_left.shape, device=self.blind_left.device) < self.blind_p)
        who = torch.randint(0, self.n_agents_blind, self.blind_left.shape, device=self.blind_left.device)
        self.blind_who = torch.where(start, who, self.blind_who)
        self.blind_left = torch.where(start, torch.full_like(self.blind_left, self.blind_k), self.blind_left)

    def observation(self, agent):
        obs = super().observation(agent)
        idx = self.world.agents.index(agent)
        blind = (self.blind_left > 0) & (self.blind_who == idx)
        return obs * (~blind).unsqueeze(-1).to(obs.dtype)