import argparse, glob, os
import numpy as np
import torch
import imageio
from PIL import Image, ImageDraw, ImageFont
from torchrl.envs.utils import ExplorationType, set_exploration_type

from common import make_experiment
from blind_task import make_blind_task

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("label")
ap.add_argument("--p", type=float, default=0.05)
ap.add_argument("--k", type=int, default=20)
ap.add_argument("--eps", type=int, default=500)
ap.add_argument("--teammates", action="store_true")
ap.add_argument("--out", default="/content/drive/MyDrive/marl_runs/videos")
args = ap.parse_args()
T = 100
os.makedirs(args.out, exist_ok=True)

kw = {}
if args.teammates:
    from benchmarl.models import DeepsetsConfig
    kw = dict(model_config=DeepsetsConfig.get_from_yaml(),
              critic_model_config=DeepsetsConfig.get_from_yaml())

ckpt = max(glob.glob(f"{args.run_dir}/**/checkpoints/*.pt", recursive=True), key=os.path.getmtime)
print("using", ckpt)
exp = make_experiment(seed=0, max_frames=1, save_dir="/tmp/clips",
                      task=make_blind_task(args.p, args.k, teammates=args.teammates),
                      restore_file=ckpt, eval_episodes=args.eps, **kw)

# Run a deterministic test rollout, optionally invoking a callback on each step.
def rollout(callback=None):
    torch.manual_seed(1234)
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        return exp.test_env.rollout(max_steps=T, policy=exp.policy, callback=callback,
                                    auto_cast_to_device=True, break_when_any_done=False)

# ---- pass 1: find the episodes ----
td = rollout()
done = td["next", "done"][..., 0]
ground = td["next", "agents", "info", "ground_rew"][..., 0]
obs = td["agents", "observation"]
if args.teammates:
    obs = obs["own"]
E, steps = done.shape
ended = done.any(1)
last = torch.where(ended, done.int().argmax(1), torch.full((E,), steps - 1, device=done.device))
mask = torch.arange(steps, device=done.device)[None, :] <= last[:, None]
dropped = ((ground != 0).any(2) & mask).any(1).cpu().numpy()
blind = ((obs == 0).all(-1) & mask[:, :, None]).cpu().numpy()          # [E, T, agents]
nblind = blind.any(2).sum(1)
last = last.cpu().numpy()

fall = [e for e in range(E) if dropped[e] and nblind[e] > 0 and last[e] > 10]
surv = sorted((e for e in range(E) if not dropped[e] and nblind[e] > 0), key=lambda e: -nblind[e])
if args.p == 0:
    surv = [e for e in range(E) if not dropped[e]]
print(f"episodes: {E} | dropped: {int(dropped.sum())} | dropped with a blind event: {len(fall)} | "
      f"survived with a blind event: {len(surv)}")

chosen = {}
if fall: chosen["falls"] = fall[0]
if surv: chosen["survives"] = surv[0]
print("chosen episodes:", chosen)

# ---- pass 2: render them ----
# Unwrap TorchRL wrappers to locate the underlying VMAS environment.
def vmas_env(env):
    e = env
    for _ in range(6):
        if hasattr(e, "base_env"):
            e = e.base_env
        else:
            break
    return getattr(e, "_env", None) or env

# Render one vectorized environment as an RGB frame.
def grab(env, i):
    return np.asarray(vmas_env(env).render(mode="rgb_array", env_index=i))

frames = {name: [] for name in chosen}
count = [0]

# Capture frames for the selected episodes during a rollout.
def cb(env, _td):
    t = count[0]
    count[0] += 1
    if t == 0 and len(chosen) == 2:
        a, b = [grab(env, i) for i in chosen.values()]
        diff = np.abs(a.astype(int) - b.astype(int)).mean()
        print("env_index check (should be > 0):", round(float(diff), 3))
    for name, i in chosen.items():
        if t < last[i]:                       # skip the final step: the env has already been reset by then
            frames[name].append((t, grab(env, i)))

rollout(callback=cb)

try:
    font = ImageFont.load_default(size=22)
except TypeError:
    font = ImageFont.load_default()

for name, i in chosen.items():
    out_frames = []
    for t, f in frames[name]:
        img = Image.fromarray(f.copy())
        d = ImageDraw.Draw(img)
        tt = min(t + 1, steps - 1)
        who = np.where(blind[i, tt])[0]
        status = f"BLIND: agent {int(who[0]) + 1}" if len(who) else "all agents see"
        d.rectangle([0, 0, img.width, 34], fill=(255, 255, 255))
        d.text((6, 4), f"{args.label} | p={args.p} k={args.k} | step {t + 1} | {status}",
               fill=(200, 0, 0) if len(who) else (0, 0, 0), font=font)
        out_frames.append(np.asarray(img))
    if name == "falls" and out_frames:       # hold the last frame with a label
        img = Image.fromarray(out_frames[-1].copy())
        ImageDraw.Draw(img).text((6, 40), "package dropped: episode ends", fill=(200, 0, 0), font=font)
        out_frames += [np.asarray(img)] * 20
    path = f"{args.out}/{args.label}_{name}_ep{i}.mp4"
    imageio.mimsave(path, out_frames, fps=10)
    print("saved", path, "| frames:", len(out_frames))