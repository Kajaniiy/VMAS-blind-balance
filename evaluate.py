import sys, glob, torch
from torchrl.envs.utils import ExplorationType, set_exploration_type
from common import make_experiment

run_dir, n_eps = sys.argv[1], int(sys.argv[2])
ckpt = sorted(glob.glob(f"{run_dir}/**/checkpoints/*.pt", recursive=True))[-1]
print("using", ckpt)

exp = make_experiment(seed=0, max_frames=1, save_dir="/tmp/eval",
                      restore_file=ckpt, eval_episodes=n_eps)

with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
    td = exp.test_env.rollout(max_steps=100, policy=exp.policy,
                              auto_cast_to_device=True,
                              break_when_any_done=False)

done = td["next", "done"][..., 0]                         # [E, T]
rew = td["next", "agents", "reward"][:, :, 0, 0]          # shared team reward, [E, T]
ground = td["next", "agents", "info", "ground_rew"][..., 0]  # [E, T, agents]
E, T = done.shape

# last step of each episode: the first done, or the final step if it never ended
ended = done.any(1)
last = torch.where(ended, done.int().argmax(1), torch.full((E,), T - 1, device=done.device))
mask = torch.arange(T, device=done.device)[None, :] <= last[:, None]

ret = (rew * mask).sum(1)
dropped = ((ground != 0).any(2) & mask).any(1)
early = ended & (last < T - 1)
success = early & ~dropped
timeout = ~early & ~dropped

print("ground_rew values seen:", ground.unique())
print(f"mean return   : {ret.mean():.2f} (std {ret.std():.2f})")
print(f"success rate  : {success.float().mean():.3f}")
print(f"drop rate     : {dropped.float().mean():.3f}")
print(f"timeout rate  : {timeout.float().mean():.3f}")
print(f"mean ep length: {(last + 1).float().mean():.1f}")

obs = td["agents", "observation"]                 # [E, T, 4, 16]
nobs = td["next", "agents", "observation"]
d_start = obs[:, 0, 0, 8:10].norm(dim=-1)
d_all = nobs[:, :, 0, 8:10].norm(dim=-1)          # package-goal distance, [E, T]
d_min = d_all.masked_fill(~mask, float("inf")).min(1).values
d_final = d_all[torch.arange(E, device=d_all.device), last]

print(f"start dist {d_start.mean():.3f} | final dist {d_final.mean():.3f} | min dist {d_min.mean():.3f}")
print(f"check: return {ret.mean():.1f} vs 100*(start-final) {(100*(d_start-d_final)).mean():.1f}")
print("mean dist by step:", [round(d_all[:, t].mean().item(), 3) for t in range(0, 100, 10)])