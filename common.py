import os

from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig


# Construct and configure a BenchMARL experiment for training or checkpoint evaluation.
def make_experiment(seed, max_frames, save_dir, task=None, restore_file=None,
                    eval_episodes=10, model_config=None, critic_model_config=None,
                    max_steps=None):
    os.makedirs(save_dir, exist_ok=True)

    config = ExperimentConfig.get_from_yaml()
    config.sampling_device = "cuda"
    config.train_device = "cuda"
    config.buffer_device = "cuda"
    config.render = False
    config.max_n_frames = max_frames
    config.save_folder = save_dir
    config.restore_file = restore_file
    config.loggers = ["csv"]
    config.share_policy_params = True
    config.on_policy_collected_frames_per_batch = 60_000
    config.on_policy_n_envs_per_worker = 600
    config.on_policy_n_minibatch_iters = 15
    config.on_policy_minibatch_size = 2_000
    config.evaluation_interval = 600_000
    config.evaluation_episodes = eval_episodes
    config.checkpoint_interval = 600_000
    config.checkpoint_at_end = True

    task = task or VmasTask.BALANCE.get_from_yaml()
    if max_steps is not None:
        task.config["max_steps"] = max_steps
    print("task config:", task.config)   # check that max_steps took effect

    return Experiment(
        task=task,
        algorithm_config=MappoConfig.get_from_yaml(),
        model_config=model_config or MlpConfig.get_from_yaml(),
        critic_model_config=critic_model_config or MlpConfig.get_from_yaml(),
        seed=seed,
        config=config,
    )