import csv, glob, os, sys
import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

from common import make_experiment
from blind_task import make_blind_task

run_dir = sys.argv[1]
n_eps = int(sys.argv[2])
k = int(sys.argv[3]) if len(sys.argv) > 3 else 10
out_csv = sys.argv[4] if len(sys.argv) > 4 else None
mode = sys.argv[5] if len(sys.argv) > 5 else "mlp"        # mlp | teammates | gru
teammates = mode == "teammates"
T = 100
P_GRID = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]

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

rows = []
for p in P_GRID:
    exp = make_experiment(seed=0, max_frames=1, save_dir="/tmp/eval_blind",
                          task=make_blind_task(p, k, teammates=teammates),
                          restore_file=ckpt, eval_episodes=n_eps, **kw)
    torch.manual_seed(1234)     # same start states and blind events for every model and p
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        td = exp.test_env.rollout(max_steps=T, policy=exp.policy,
                                  auto_cast_to_device=True, break_when_any_done=False)

    done = td["next", "done"][..., 0]
    rew = td["next", "agents", "reward"][:, :, 0, 0]
    ground = td["next", "agents", "info", "ground_rew"][..., 0]
    obs = td["agents", "observation"]
    nobs = td["next", "agents", "observation"]
    if teammates:
        obs, nobs = obs["own"], nobs["own"]
    E, steps = done.shape

    ended = done.any(1)
    last = torch.where(ended, done.int().argmax(1), torch.full((E,), steps - 1, device=done.device))
    mask = torch.arange(steps, device=done.device)[None, :] <= last[:, None]

    ret = (rew * mask).sum(1)
    dropped = ((ground != 0).any(2) & mask).any(1)
    d_all = nobs[:, :, 0, 8:10].norm(dim=-1)
    d_final = d_all[torch.arange(E, device=d_all.device), last]
    d0 = obs[:, 0, 0, 8:10].norm(dim=-1)
    zero_share = ((obs == 0).all(-1) & mask[:, :, None]).float().sum() / (mask.sum() * obs.shape[2])

    row = dict(ckpt=ckpt, p=p, k=k, episodes=E, ret=ret.mean().item(),
               ret_se=(ret.std() / E ** 0.5).item(), drop=dropped.float().mean().item(),
               final_dist=d_final.mean().item(), start_dist=d0.mean().item(),
               zero_share=zero_share.item())
    rows.append(row)
    print(f"p={p:<6} k={k} | return {row['ret']:.1f} +- {row['ret_se']:.1f} | drop {row['drop']:.3f} | "
          f"start {row['start_dist']:.3f} final {row['final_dist']:.3f} | zero-obs share {row['zero_share']:.3f}")

base = rows[0]["ret"]
print("return kept vs p=0:", [round(r["ret"] / base, 2) for r in rows])

if out_csv:
    new = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    print("appended to", out_csv)