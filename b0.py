import sys
from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
max_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 3_000_000
save_dir = sys.argv[3] if len(sys.argv) > 3 else "results/b0"

config = ExperimentConfig.get_from_yaml()
config.sampling_device = "cuda"
config.train_device = "cuda"
config.buffer_device = "cuda"
config.render = False 
config.max_n_frames = max_frames
config.save_folder = save_dir
config.loggers = ["csv"]
config.checkpoint_interval = 600_000          # or a number of frames, to resume after a disconnect
config.checkpoint_at_end = True
config.share_policy_params = True       # full parameter sharing: required for this project
config.on_policy_collected_frames_per_batch = 60_000
config.on_policy_n_envs_per_worker = 600
config.on_policy_n_minibatch_iters = 15
config.on_policy_minibatch_size = 2_000
config.evaluation_interval = 600_000
config.checkpoint_at_end = True
config.checkpoint_interval = 600_000

task = VmasTask.BALANCE.get_from_yaml()

experiment = Experiment(
    task=task,
    algorithm_config=MappoConfig.get_from_yaml(),
    model_config=MlpConfig.get_from_yaml(),
    critic_model_config=MlpConfig.get_from_yaml(),
    seed=seed,
    config=config,
)

print(config.train_device, config.sampling_device)


experiment.run()