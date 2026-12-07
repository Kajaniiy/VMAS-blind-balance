import glob, os, sys
import numpy as np
import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

from common import make_experiment
from blind_task import make_blind_task

run_dir = sys.argv[1]
n_eps = int(sys.argv[2])
p = float(sys.argv[3])
k = int(sys.argv[4])
mode = sys.argv[5] if len(sys.argv) > 5 else "mlp"          # mlp | teammates | gru
teammates = mode == "teammates"
T = 100

kw = {}
if mode == "teammates":
    from benchmarl.models import DeepsetsConfig
    kw = dict(model_config=DeepsetsConfig.get_from_yaml(),
              critic_model_config=DeepsetsConfig.get_from_yaml())
elif mode == "gru":
    from benchmarl.models import GruConfig
    kw = dict(model_config=GruConfig.get_from_yaml())

ckpt = max(glob.glob(f"{run_dir}/**/checkpoints/*.pt", recursive=True), key=os.path.getmtime)
print("using", ckpt)

exp = make_experiment(seed=0, max_frames=1, save_dir="/tmp/behaviour",
                      task=make_blind_task(p, k, teammates=teammates),
                      restore_file=ckpt, eval_episodes=n_eps, **kw)
torch.manual_seed(1234)
with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
    td = exp.test_env.rollout(max_steps=T, policy=exp.policy,
                              auto_cast_to_device=True, break_when_any_done=False)

obs = td["agents", "observation"]
if teammates:
    obs = obs["own"]
act = td["agents", "action"]                                   # [E, T, 4, 2]
done = td["next", "done"][..., 0]
E, steps = done.shape

ended = done.any(1)
last = torch.where(ended, done.int().argmax(1), torch.full((E,), steps - 1, device=done.device))
mask = torch.arange(steps, device=done.device)[None, :] <= last[:, None]

is_zero = (obs == 0).all(-1)                                   # [E, T, 4]
blind = is_zero & mask[:, :, None]
sighted = (~is_zero) & mask[:, :, None]
anyblind = blind.any(2)                                        # [E, T]
norm = act.norm(dim=-1)                                        # [E, T, 4]

calm = sighted & ~anyblind[:, :, None]       # sighted agents, no blind teammate at this step
team = sighted & anyblind[:, :, None]        # sighted agents while a teammate is blind

print(f"blind agent-steps: {int(blind.sum())} | share of agent-steps: {blind.float().sum().item() / (mask.sum().item() * 4):.3f}")

a_b = act[blind]
print("blind agent action: mean", [round(x, 3) for x in a_b.mean(0).tolist()],
      "| std across all blind steps", [round(x, 4) for x in a_b.std(0).tolist()])
a_c = act[calm]
print("sighted agent action (no event): mean", [round(x, 3) for x in a_c.mean(0).tolist()])
print(f"mean |action|: blind {norm[blind].mean():.3f} | sighted, no event {norm[calm].mean():.3f} "
      f"| sighted teammates during an event {norm[team].mean():.3f}")

num, den = 0.0, 0.0
for t in range(steps):
    tm, cm = team[:, t, :], calm[:, t, :]
    if tm.sum() > 0 and cm.sum() > 0:
        num += tm.sum().item() * (norm[:, t, :][tm].mean() - norm[:, t, :][cm].mean()).item()
        den += tm.sum().item()
print(f"teammates' mean |action| change during an event (time-matched): {num / den:+.3f}")

# ---- memory test: what does a blind agent do relative to what it was doing just before? ----
A = act.cpu().numpy()
B = blind.cpu().numpy()
S = sighted.cpu().numpy()

within_std, dist_to_pre, first_dist, last_dist, n_events = [], [], [], [], 0
for e in range(E):
    for a in range(4):
        b = B[e, :, a]
        prev = np.concatenate([[False], b[:-1]])
        for s in np.where(b & ~prev)[0]:
            if s == 0:
                continue
            j = s
            while j < steps and b[j]:
                j += 1
            seg = A[e, s:j, a]                      # actions during the event
            pre = A[e, s - 1, a]                    # action on the last sighted step
            d = np.linalg.norm(seg - pre, axis=-1)
            n_events += 1
            within_std.append(seg.std(0).mean())
            dist_to_pre.append(d.mean())
            first_dist.append(d[0])
            last_dist.append(d[-1])

both = S[:, 1:, :] & S[:, :-1, :]                   # sighted at two consecutive steps
step_change = np.linalg.norm(A[:, 1:, :] - A[:, :-1, :], axis=-1)[both].mean()

print(f"\nevents analysed: {n_events}")
print(f"within an event, mean std of the blind agent's force: {np.mean(within_std):.4f} "
      "(0 = one constant force; above 0 = the force changes during the event)")
print(f"distance of the blind force from the pre-blind force: first step {np.mean(first_dist):.3f}"
      f" | last step {np.mean(last_dist):.3f} | average over the event {np.mean(dist_to_pre):.3f}")
print(f"reference: usual step-to-step change in a sighted agent's force: {step_change:.3f}")