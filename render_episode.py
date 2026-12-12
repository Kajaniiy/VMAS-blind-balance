import glob, os, sys
import imageio
import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type
from common import make_experiment

run_dir = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
out = sys.argv[3] if len(sys.argv) > 3 else "/content/episode.mp4"
max_steps = int(sys.argv[4]) if len(sys.argv) > 4 else 100

ckpt = max(glob.glob(f"{run_dir}/**/checkpoints/*.pt", recursive=True), key=os.path.getmtime)
print("using", ckpt)

exp = make_experiment(seed=seed, max_frames=1, save_dir="/tmp/render",
                      restore_file=ckpt, eval_episodes=1, max_steps=max_steps)

frames = []
# Save a rendered frame from the environment at each rollout step.
def callback(env, td):
    frames.append(env.render(mode="rgb_array", agent_index_focus=None))

with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
    td = exp.test_env.rollout(max_steps=max_steps, policy=exp.policy,
                              callback=callback, auto_cast_to_device=True,
                              break_when_any_done=True)

print("frames:", len(frames), "| steps:", td.shape[-1])
imageio.mimsave(out, frames, fps=15)
print("saved", out)