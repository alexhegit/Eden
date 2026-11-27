"""``TerrainLevelSampling`` in ``eden/managers/terms/curricula/terrain_level.py``.

The curriculum places a box on the cells of a 3-row, 2-column flat terrain grid through the real
``ResetBaseOnTerrainCell`` event. The episode is short enough to run to its time limit in a few steps. Episodes end
through three termination terms on the box's height: ``lifted`` (above 2 m), ``dropped`` (below 0.2 m, the fall
term) and ``time_out``. The box's height is also the tracking reward, so a box resting at 1 m is tracked and one
resting at 0.5 m falls below the gate.
"""

from __future__ import annotations

import pytest
import torch

from eden import terminations
from eden.envs.base import env_class_for_config
from eden.managers.reward_manager import REWARD_TERM_REGISTRY
from eden.managers.termination_manager import TERMINATION_TERM_REGISTRY
from eden.managers.terms.curricula.terrain_level import TerrainLevelSampling
from eden.managers.terms.events.resets import ResetBaseOnTerrainCell
from eden.options import BoxOptions, EnvOptions, SceneOptions, TerrainOptions
from eden.options.managers.curricula import CurriculumManagerOptions
from eden.options.managers.events import EventManagerOptions
from eden.options.managers.rewards import RewardManagerOptions, RewardTermOptions
from eden.options.managers.terminations import TerminationManagerOptions
from eden.terms import DoneTerm
from eden.utils.configs import EdenRLConfig
from eden.utils.terrains import FlatTerrain

pytestmark = pytest.mark.requires_genesis

NUM_ENVS = 8
NUM_ROWS = 3
NUM_COLS = 2
RESTING, SLACK = 1.0, 0.5
LIFTED, DROPPED = 3.0, 0.05
EPISODE_LENGTH_S = 0.1


@TERMINATION_TERM_REGISTRY.register()
def tl_test_box_lifted(env) -> torch.Tensor:
    return env.entities["box"].get_pos()[:, 2] > 2.0


@TERMINATION_TERM_REGISTRY.register()
def tl_test_box_dropped(env) -> torch.Tensor:
    return env.entities["box"].get_pos()[:, 2] < 0.2


@REWARD_TERM_REGISTRY.register()
def tl_test_box_height(env) -> torch.Tensor:
    return env.entities["box"].get_pos()[:, 2]


def _config() -> EdenRLConfig:
    return EdenRLConfig(
        env_options=EnvOptions(num_envs=NUM_ENVS, episode_length_s=EPISODE_LENGTH_S),
        scene_options=SceneOptions(
            terrain=TerrainOptions(
                subterrain_size=(8.0, 8.0),
                terrain_generators=[[FlatTerrain.configure(), FlatTerrain.configure()] for _ in range(NUM_ROWS)],
            ),
            box=BoxOptions(size=(0.1, 0.1, 0.1), default_root_pos=(0.0, 0.0, RESTING)),
        ),
        reward_options=RewardManagerOptions(
            track_linear_velocity=RewardTermOptions(name="tl_test_box_height"),
        ),
        termination_options=TerminationManagerOptions(
            time_out=DoneTerm.configure(func=terminations.time_out, time_out=True),
            lifted=DoneTerm.configure(func=tl_test_box_lifted),
            dropped=DoneTerm.configure(func=tl_test_box_dropped),
        ),
        curriculum_options=CurriculumManagerOptions(
            terrain_level=TerrainLevelSampling.configure(down_term="dropped", max_init_level=0),
        ),
        event_options=EventManagerOptions(
            reset_base=ResetBaseOnTerrainCell.configure(entity_name="box", sampler="terrain_level"),
        ),
    )


@pytest.fixture(scope="module")
def level_env():
    config = _config()
    env = env_class_for_config(config).from_config(config, show_viewer=False)
    env.build()
    env.reset()
    return env


def _term(env) -> TerrainLevelSampling:
    return env.curriculum_manager.get_term("terrain_level")


def _step_from(env, set_box_heights, heights) -> None:
    """Place the boxes, then take one step: the terminations grade the placement and the done envs reset."""
    set_box_heights(env, heights)
    env.step(torch.zeros(NUM_ENVS, 0, device=env.device))


def _run_full_episode(env, set_box_heights, height) -> None:
    """Keep the boxes at ``height`` until every env reaches the time limit, which ends the episode without a fall."""
    for _ in range(env.max_episode_length):
        _step_from(env, set_box_heights, [height] * NUM_ENVS)


def _box_rows(env) -> torch.Tensor:
    """The terrain row of the cell each box rests over, read from its position."""
    origins = env.entities["terrain"].subterrain_origins.reshape(-1, 3)
    nearest = torch.cdist(env.entities["box"].get_pos()[:, :2], origins[:, :2]).argmin(dim=1)
    return torch.div(nearest, NUM_COLS, rounding_mode="floor")


def test_survival_with_tracking_moves_each_env_one_row_up(level_env, set_box_heights):
    term = _term(level_env)
    assert term.terrain_levels.tolist() == [0] * NUM_ENVS

    _run_full_episode(level_env, set_box_heights, SLACK)
    assert term.terrain_levels.tolist() == [0] * NUM_ENVS

    _run_full_episode(level_env, set_box_heights, RESTING)

    assert term.terrain_levels.tolist() == [1] * NUM_ENVS
    assert _box_rows(level_env).tolist() == [1] * NUM_ENVS


def test_fall_moves_each_env_one_row_down_and_stops_at_row_zero(level_env, set_box_heights):
    term = _term(level_env)

    _step_from(level_env, set_box_heights, [DROPPED] * NUM_ENVS)
    assert term.terrain_levels.tolist() == [0] * NUM_ENVS

    _step_from(level_env, set_box_heights, [DROPPED] * NUM_ENVS)
    assert term.terrain_levels.tolist() == [0] * NUM_ENVS


def test_early_end_without_a_fall_keeps_its_row(level_env, set_box_heights):
    term = _term(level_env)
    _run_full_episode(level_env, set_box_heights, RESTING)
    assert term.terrain_levels.tolist() == [1] * NUM_ENVS

    _step_from(level_env, set_box_heights, [LIFTED] * NUM_ENVS)

    assert term.terrain_levels.tolist() == [1] * NUM_ENVS


def test_env_passing_the_top_row_restarts_on_a_row_of_the_grid(level_env, set_box_heights):
    term = _term(level_env)
    _run_full_episode(level_env, set_box_heights, RESTING)
    assert term.terrain_levels.tolist() == [2] * NUM_ENVS

    _run_full_episode(level_env, set_box_heights, RESTING)

    levels = term.terrain_levels
    assert ((levels >= 0) & (levels < NUM_ROWS)).all()
    assert _box_rows(level_env).tolist() == levels.tolist()


def test_checkpoint_restores_each_env_row(level_env, set_box_heights):
    term = _term(level_env)
    _run_full_episode(level_env, set_box_heights, RESTING)
    levels = term.terrain_levels.clone()

    term.load_state_dict(term.state_dict())

    assert term.terrain_levels.tolist() == levels.tolist()
