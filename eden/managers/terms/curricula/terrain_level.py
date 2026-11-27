"""Terrain-level curriculum: each env moves up and down the difficulty rows of its terrain grid.

:class:`TerrainLevelSampling` owns each env's difficulty row. An episode that falls moves its env one row down, and one
that lasts long enough without falling and tracks well enough moves it one row up. It is a
:class:`~eden.managers.resets.sampling.ResetConfigSampler` over the terrain cells: the reset event that places the
robot binds it and calls :meth:`TerrainLevelSampling.sample`, because the reset events run before the curriculum
manager's own ``reset()`` (see :mod:`eden.managers.resets.sampling`).
"""

from __future__ import annotations

import torch

from eden.managers.curriculum_manager import CURRICULUM_TERM_REGISTRY, CurriculumTerm
from eden.managers.resets.sampling import ResetConfigSampler


@CURRICULUM_TERM_REGISTRY.register()
class TerrainLevelSampling(CurriculumTerm, ResetConfigSampler):
    """Move each env a terrain row up after a tracked episode, down after a fall.

    On each reset of an env, the episode that just ended moves its row: one down when ``down_term`` fired, one up
    when it did not fire, lasted at least ``up_frac`` of the maximum episode length, and its mean ``track_term``
    reward reached ``min_track_reward``, and unchanged otherwise. An env whose row would pass the top restarts on a
    uniformly random row. A first spawn draws its row uniformly from ``[0, max_init_level]``, and every reset draws
    its column uniformly over the grid. At eval (``env.training`` False) the cell is drawn uniformly over the whole
    grid and no row moves, so evaluation grades the policy on the full terrain.

    The bound configuration set is the grid of terrain cells, ordered row by row: cell ``row * num_cols + col``.

    Attributes
    ----------
    terrain_entity_name
        Terrain entity whose ``subterrain_origins`` grid gives the number of rows and columns.
    down_term
        Termination term whose firing at an episode's end moves its env down one row, e.g. ``fell_over``.
    up_frac
        Fraction of the maximum episode length an episode must last, without ``down_term``, to move its env up.
        Must lie in (0, 1].
    track_term
        Reward term whose per-step mean over the episode gates the move up, e.g. ``track_linear_velocity``.
    min_track_reward
        Mean per-step value of ``track_term`` an episode must reach to move its env up. Must lie in (0, 1].
    max_init_level
        Highest row a first spawn can draw.
    """

    terrain_entity_name: str = "terrain"
    down_term: str = "fell_over"
    up_frac: float = 0.5
    track_term: str = "track_linear_velocity"
    min_track_reward: float = 0.6
    max_init_level: int = 2

    def build(self) -> None:
        if not 0.0 < self.up_frac <= 1.0:
            raise ValueError(f"TerrainLevelSampling: up_frac={self.up_frac!r} must lie in (0, 1].")
        if not 0.0 < self.min_track_reward <= 1.0:
            raise ValueError(f"TerrainLevelSampling: min_track_reward={self.min_track_reward!r} must lie in (0, 1].")
        terrain = self._env.entities[self.terrain_entity_name]
        self._num_levels, self._num_cols = terrain.subterrain_origins.shape[:2]
        terminations = self._env.termination_manager
        if self.down_term not in terminations.active_terms:
            raise ValueError(
                f"TerrainLevelSampling: down_term='{self.down_term}' is not an active termination term. Active "
                f"termination terms: {', '.join(terminations.active_terms) or '(none)'}."
            )
        rewards = self._env.reward_manager
        if self.track_term not in rewards.active_terms:
            raise ValueError(
                f"TerrainLevelSampling: track_term='{self.track_term}' is not an active reward term. Active "
                f"reward terms: {', '.join(rewards.active_terms) or '(none)'}."
            )
        max_init = min(self.max_init_level, self._num_levels - 1)
        with torch.inference_mode(False):
            self._first_spawn_levels = torch.randint(0, max_init + 1, (self.num_envs,), device=self.device)
        self._require_bound_at_build(self._env)

    def _on_bind(self, num_configs: int) -> None:
        if num_configs != self._num_levels * self._num_cols:
            raise ValueError(
                f"TerrainLevelSampling proposes cells of the {self._num_levels} x {self._num_cols} terrain grid, but "
                f"{self._consumer} bound it to {num_configs} configurations. Fix: bind it from the reset event that "
                "places the robot on the terrain cells."
            )

    @property
    def terrain_levels(self) -> torch.Tensor:
        """``(num_envs,)`` long: each env's row.

        The row of its running episode, or for an env whose next reset is a first spawn, the row that reset places
        it on. Derived on every read, so writing into the returned tensor changes nothing.
        """
        episode_levels = torch.div(self.assignment, self._num_cols, rounding_mode="floor")
        return torch.where(self.first_spawn, self._first_spawn_levels, episode_levels)

    def _draw(self, selected: torch.Tensor) -> torch.Tensor:
        """Move the rows of the ended episodes and propose a cell for every env.

        Runs from the reset event before the root pose is rewritten, so the termination flags still belong to the
        episode that just ended. Computed for every env and committed under the ``selected`` mask.
        """
        if not self._env.training:
            return torch.randint(self._num_configs, (self.num_envs,), device=self.device)
        terminations = self._env.termination_manager
        ended = (
            selected
            & ~self.first_spawn
            & terminations.dones
            & ~terminations.solver_errors
            & (self._env.episode_length_buf > 0)
        )
        fell = ended & terminations.get_term_dones(self.down_term)
        lasted = self._env.episode_length_buf >= self.up_frac * self._env.max_episode_length
        # The reward sums are dt-scaled, so dividing by the episode's seconds gives the mean per-step value.
        episode_seconds = self._env.episode_length_buf.clamp(min=1) * self._env.dt
        track_means = self._env.reward_manager.get_episode_sum(self.track_term) / episode_seconds
        tracked = track_means >= self.min_track_reward
        survived = ended & ~fell & lasted & tracked
        levels = self.terrain_levels + survived.long() - fell.long()
        # Envs that passed the top row restart on a uniformly random row; no env goes below row 0.
        random_levels = torch.randint(0, self._num_levels, levels.shape, device=self.device)
        levels = torch.where(levels >= self._num_levels, random_levels, levels).clamp(min=0)
        cols = torch.randint(self._num_cols, (self.num_envs,), device=self.device)
        return levels * self._num_cols + cols

    def compute(self) -> dict[str, torch.Tensor]:
        return {"mean_terrain_level": self.terrain_levels.float().mean()}

    def _sampler_state(self) -> dict:
        """Each env's row, with the grid's row count to check the checkpoint against."""
        return {"num_levels": self._num_levels, "terrain_levels": self.terrain_levels.detach().cpu().clone()}

    def _load_sampler_state(self, state: dict) -> None:
        """Restore the rows. Under a different ``num_envs``, each env draws one of the saved rows.

        The saved rows are a distribution over difficulty rather than a per-env identity, since envs respawn on
        load, so a run resumed with more or fewer envs keeps the row mix it had reached.
        """
        if state["num_levels"] != self._num_levels:
            raise ValueError(
                f"TerrainLevelSampling: the checkpoint holds rows of a {state['num_levels']}-row terrain grid, this "
                f"env's has {self._num_levels} rows. Fix: resume with the terrain grid the checkpoint was trained on."
            )
        levels = state["terrain_levels"].to(self.device)
        if levels.numel() != self.num_envs:
            levels = levels[torch.randint(levels.numel(), (self.num_envs,), device=self.device)]
        self._first_spawn_levels.copy_(levels)
