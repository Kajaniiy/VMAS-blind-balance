import os, sys
from common import make_experiment

seed = int(sys.argv[1]); frames = int(sys.argv[2]); save_dir = sys.argv[3]
os.makedirs(save_dir, exist_ok=True)
make_experiment(seed, frames, save_dir).run()