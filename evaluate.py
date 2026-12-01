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
print(td)