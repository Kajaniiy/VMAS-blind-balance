import sys
from common import make_experiment
from blind_task import make_blind_task

seed = int(sys.argv[1]); frames = int(sys.argv[2])
save_dir = sys.argv[3]; p = float(sys.argv[4])

make_experiment(seed, frames, save_dir, task=make_blind_task(p, k=10)).run()