import torch
from vmas.scenarios.balance import Scenario as BalanceScenario


class Scenario(BalanceScenario):
    """Balance with transient blind events. blind_p: number or list (one drawn per env per
    reset). teammates=True returns {"self": 16 numbers, "teammates": [3, 4] set}."""

    # Initialize the Balance world and per-environment blindness-event state.
    def make_world(self, batch_dim, device, **kwargs):
        p = kwargs.pop("blind_p", 0.0)
        self.blind_k = int(kwargs.pop("blind_k", 10))
        self.teammates = bool(kwargs.pop("teammates", False))
        world = super().make_world(batch_dim, device, **kwargs)
        choices = list(p) if isinstance(p, (list, tuple)) else [float(p)]
        self.p_choices = torch.tensor(choices, dtype=torch.float32, device=device)
        self.n_agents_blind = len(world.agents)
        self.blind_left = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.blind_who = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.p_env = self._sample_p(batch_dim)
        return world

    # Sample each environment's blindness probability from the configured choices.
    def _sample_p(self, n):
        idx = torch.randint(0, len(self.p_choices), (n,), device=self.p_choices.device)
        return self.p_choices[idx]

    # Reset Balance state and clear or resample blindness state for the reset environments.
    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        if env_index is None:
            self.blind_left[:] = 0
            self.p_env = self._sample_p(self.blind_left.shape[0])
        else:
            self.blind_left[env_index] = 0
            self.p_env[env_index] = self._sample_p(1)[0]

    # Advance active blind-event timers and probabilistically start new events.
    def post_step(self):
        super().post_step()
        idle = self.blind_left == 0
        self.blind_left = (self.blind_left - 1).clamp(min=0)
        start = idle & (torch.rand(self.blind_left.shape, device=self.blind_left.device) < self.p_env)
        who = torch.randint(0, self.n_agents_blind, self.blind_left.shape, device=self.blind_left.device)
        self.blind_who = torch.where(start, who, self.blind_who)
        self.blind_left = torch.where(start, torch.full_like(self.blind_left, self.blind_k), self.blind_left)

    # Return the agent observation, masking it during blind events and optionally adding teammates.
    def observation(self, agent):
        obs = super().observation(agent)
        idx = self.world.agents.index(agent)
        blind = (self.blind_left > 0) & (self.blind_who == idx)
        keep = (~blind).to(obs.dtype)
        obs = obs * keep.unsqueeze(-1)
        if not self.teammates:
            return obs
        others = [a for a in self.world.agents if a is not agent]
        sets = torch.stack(
            [torch.cat([a.state.pos - agent.state.pos, a.state.vel - agent.state.vel], dim=-1)
             for a in others], dim=1)                        # [batch, 3, 4], no agent IDs
        sets = sets * keep[:, None, None]
        return {"own": obs, "teammates": sets}