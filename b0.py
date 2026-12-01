import sys
from common import make_experiment

seed = int(sys.argv[1])
frames = int(sys.argv[2])
save_dir = sys.argv[3]
max_steps = int(sys.argv[4]) if len(sys.argv) > 4 else None   # omit for the default 100

make_experiment(seed, frames, save_dir, max_steps=max_steps).run()