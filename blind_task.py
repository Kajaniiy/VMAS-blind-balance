import copy
import types

from benchmarl.environments import VmasTask
from torchrl.envs.libs.vmas import VmasEnv

from blind_balance import Scenario


def _blind_get_env_fun(self, num_envs, continuous_actions, seed, device):
    config = copy.deepcopy(self.config)
    config["blind_p"] = self.blind_p
    config["blind_k"] = self.blind_k
    config["teammates"] = self.teammates
    return lambda: VmasEnv(
        scenario=Scenario(),
        num_envs=num_envs,
        continuous_actions=continuous_actions,
        seed=seed,
        device=device,
        categorical_actions=True,
        clamp_actions=True,
        **config,
    )


def make_blind_task(p, k=10, max_steps=None, teammates=False):
    task = VmasTask.BALANCE.get_from_yaml()
    if max_steps is not None:
        task.config["max_steps"] = max_steps
    task.blind_p = p
    task.blind_k = k
    task.teammates = teammates
    task.get_env_fun = types.MethodType(_blind_get_env_fun, task)
    return taskimport copy
import types

from benchmarl.environments import VmasTask
from torchrl.envs.libs.vmas import VmasEnv

from blind_balance import Scenario


def _blind_get_env_fun(self, num_envs, continuous_actions, seed, device):
    config = copy.deepcopy(self.config)
    config["blind_p"] = self.blind_p
    config["blind_k"] = self.blind_k
    config["teammates"] = self.teammates
    return lambda: VmasEnv(
        scenario=Scenario(),
        num_envs=num_envs,
        continuous_actions=continuous_actions,
        seed=seed,
        device=device,
        categorical_actions=True,
        clamp_actions=True,
        **config,
    )


def make_blind_task(p, k=10, max_steps=None, teammates=False):
    task = VmasTask.BALANCE.get_from_yaml()
    if max_steps is not None:
        task.config["max_steps"] = max_steps
    task.blind_p = p
    task.blind_k = k
    task.teammates = teammates
    task.get_env_fun = types.MethodType(_blind_get_env_fun, task)
    return task