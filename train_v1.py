import sys
from benchmarl.models import DeepsetsConfig
from common import make_experiment
from blind_task import make_blind_task

seed = int(sys.argv[1]); frames = int(sys.argv[2]); save_dir = sys.argv[3]
P_GRID = [0.005, 0.01, 0.02, 0.05]

exp = make_experiment(seed, frames, save_dir,
                      task=make_blind_task(P_GRID, k=10, teammates=True),
                      model_config=DeepsetsConfig.get_from_yaml(),
                      critic_model_config=DeepsetsConfig.get_from_yaml())
print(exp.policy)
exp.run()