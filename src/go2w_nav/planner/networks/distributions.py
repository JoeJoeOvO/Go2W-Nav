"""Shared navigation backbone with categorical skill and conditional cmd heads.

The probability is p(skill|obs)*p(cmd_skill|skill,obs). Unselected command heads
must not contribute to PPO's log probability. Actions are squashed normals;
training stores the pre-tanh sample to avoid inverse-tanh numerical instability.
"""

import torch
from torch.distributions import Categorical, Normal
from torch.nn import functional as F

from ..skill_interface.contracts import CMD_DIMS, GAIT_PROPRIO_DIM, GAIT_REMAINING_INDEX
from ..skill_interface.gait import ROLL_THRESHOLD
from ..skill_interface.gait3 import GAIT3_CMD_DIMS, GAIT3_PROPRIO_DIM, GAIT3_REMAINING_INDEX


class HybridDistribution:
    """Hybrid sampling and likelihoods on the actor's registered heads."""

    @property
    def _active_cmd_dims(self):
        if hasattr(self, "cmd_dims"):
            return self.cmd_dims
        return GAIT3_CMD_DIMS if getattr(self, "skill_set", "default") == "gait3" else CMD_DIMS

    def _distributions(self, means):
        for index, (mean, log_std) in enumerate(zip(means, self.log_std)):
            std = log_std.clamp(-5, 1).exp()
            if index == 0 and self.mode_head is not None:
                # Expand [vx,vy,yaw,height,frequency,clearance,roll,pitch] for the executor.
                mean = torch.cat((mean[:, :5], mean.new_zeros(len(mean), 4), mean[:, 5:]), 1)
                std = torch.cat((std[:5], std.new_ones(4), std[5:]))
            yield index, Normal(mean, std, validate_args=False)

    def command_mask(self, observation, skill, raw=None):
        cmd_dims = self._active_cmd_dims
        dimensions = skill.new_tensor(cmd_dims)[skill]
        mask = torch.arange(max(cmd_dims), device=skill.device)[None] < dimensions[:, None]
        if getattr(self, "skill_set", "default") == "gait3":
            mask[:, 1] &= skill != 3  # Climb vy is fixed at index 3 in 4-skill mode.
            if self.proprio_dim == GAIT3_PROPRIO_DIM:
                holding = (observation["proprio"][:, GAIT3_REMAINING_INDEX] > 1e-6) & ((skill == 1) | (skill == 2))
                mask[:, 3:6] &= ~holding[:, None]
            return mask & (observation["proprio"][:, -1:] < 0.5)
        mask[:, 1] &= skill != 1  # Climb vy is fixed.
        if self.proprio_dim == GAIT_PROPRIO_DIM:
            holding = (observation["proprio"][:, GAIT_REMAINING_INDEX] > 1e-6) & (skill == 0)
            mask[:, 4:10] &= ~holding[:, None]
        if self.mode_head is not None:
            mask[:, 5:9] = False
        if raw is not None:
            rolling = (skill == 0) & (raw[:, 8].tanh() > ROLL_THRESHOLD)
            mask[rolling, 4:8] = False
            mask[rolling, 9] = False
        return mask & (observation["proprio"][:, -1:] < 0.5)

    def _validate_prediction(self, prediction):
        logits, means, value = prediction
        # One boundary check replaces the distributions' repeated per-parameter
        # CUDA synchronizations. Clamped finite log_std gives a positive scale.
        values = (logits, *means, value, *self.log_std)
        if not torch.cat([tensor.reshape(-1) for tensor in values]).isfinite().all():
            raise ValueError("Planner predictions and distribution parameters must be finite")

    def _routing_categorical(self, logits):
        eps = float(getattr(self, "skill_explore_eps", 0.0))
        if eps > 0.0:
            legal = torch.isfinite(logits)
            probs = torch.softmax(logits, dim=-1)
            uniform = legal.to(probs.dtype) / legal.sum(dim=-1, keepdim=True).clamp_min(1)
            return Categorical(probs=(1.0 - eps) * probs + eps * uniform, validate_args=False)
        return Categorical(logits=logits, validate_args=False)

    def sample(self, observation, allowed=None, deterministic=False, prediction=None):
        logits, means, value = self(observation) if prediction is None else prediction
        self._validate_prediction((logits, means, value))
        if allowed is not None:
            if not allowed.any(-1).all():
                raise ValueError("Each environment requires at least one executable skill")
            logits = logits.masked_fill(~allowed, -torch.inf)
        categorical = self._routing_categorical(logits)
        skill = logits.argmax(-1) if deterministic else categorical.sample()
        cmd_dims = self._active_cmd_dims
        max_dim = max(cmd_dims)
        raw = logits.new_zeros((len(logits), max_dim))
        for index, normal in self._distributions(means):
            sample = normal.mean
            if not deterministic:
                # Same standard-normal draws/arithmetic as Normal.sample, but
                # no torch.normal scale check/synchronization after validation.
                # Keep sampling detached: PPO uses score-function gradients.
                with torch.no_grad():
                    sample = normal.rsample()
            # Fixed-shape selection avoids two boolean-index/nonzero operations
            # per head, while drawing exactly the original samples in order.
            raw = torch.where((skill == index)[:, None], F.pad(sample, (0, max_dim - cmd_dims[index])), raw)
        if self.mode_head is not None:
            modes = Categorical(logits=means[-1], validate_args=False)
            mode = means[-1].argmax(-1) if deterministic else modes.sample()
            # Transport the selected mode in the four unused command slots.
            flags = F.one_hot(mode, 3).to(raw.dtype)
            raw[:, 5:9] = torch.stack((flags[:, 1], torch.zeros_like(raw[:, 6]), flags[:, 2], flags[:, 0]), 1)
        command_mask = self.command_mask(observation, skill, raw)
        log_prob = self._log_prob(logits, means, skill, raw, command_mask, observation)
        return {
            "skill": skill,
            "command": raw.tanh(),
            "raw_command": raw,
            "command_mask": command_mask,
            "log_prob": log_prob,
            "value": value,
        }

    def _log_prob(self, logits, means, skill, raw, command_mask, observation):
        cmd_dims = self._active_cmd_dims
        result = self._routing_categorical(logits).log_prob(skill)
        for index, normal in self._distributions(means):
            u = raw[:, : cmd_dims[index]]
            # Stable log(1-tanh(u)^2), including the squash Jacobian.
            log_jacobian = 2 * (torch.log(u.new_tensor(2.0)) - u - F.softplus(-2 * u))
            density = normal.log_prob(u) - log_jacobian
            density = density * command_mask[:, : cmd_dims[index]]
            term = density.sum(-1)
            result = result + torch.where(skill == index, term, torch.zeros_like(term))
        if self.mode_head is not None:
            mode = raw[:, [8, 5, 7]].argmax(-1)
            free = (skill == 0) & (observation["proprio"][:, GAIT_REMAINING_INDEX] <= 1e-6)
            result = result + Categorical(logits=means[-1], validate_args=False).log_prob(mode) * free
        return result

    def evaluate(
        self,
        observation,
        skill,
        raw_command,
        allowed=None,
        return_entropy=False,
        *,
        return_entropy_components=False,
        command_mask=None,
        validate=True,
    ):
        logits, means, value = self(observation)
        if validate:
            self._validate_prediction((logits, means, value))
        if allowed is not None:
            logits = logits.masked_fill(~allowed, -torch.inf)
        active = observation["proprio"][:, -1] < 0.5
        if command_mask is None:
            command_mask = self.command_mask(observation, skill, raw_command)
        log_prob = self._log_prob(logits, means, skill, raw_command, command_mask, observation)
        if not (return_entropy or return_entropy_components):
            return log_prob, value
        if self.proprio_dim == GAIT3_PROPRIO_DIM:
            holding = observation["proprio"][:, GAIT3_REMAINING_INDEX] > 1e-6
        elif self.proprio_dim == GAIT_PROPRIO_DIM:
            holding = observation["proprio"][:, GAIT_REMAINING_INDEX] > 1e-6
        else:
            holding = None
        components = self._entropy_components(logits, means, active, holding)
        if return_entropy_components:
            return log_prob, value, components
        # Retain the scalar-return API, now a decoupled regularizer rather than
        # the joint differential entropy of unequal-dimensional action spaces.
        return log_prob, value, components["skill"] + components["command"]

    def _entropy_components(self, logits, means, active, gait_holding=None):
        """Separate routing exploration from per-active-dimension command entropy.

        Detach skill probabilities only in the command regularizer. Otherwise
        a low (possibly negative) command entropy directly penalizes selecting
        that skill, even when its actions have equal task return. Command heads
        and the shared backbone still receive command-entropy gradients.
        """
        categorical = self._routing_categorical(logits)
        routing = active & torch.isfinite(logits).sum(-1).gt(1)
        conditional = []
        is_gait3 = getattr(self, "skill_set", "default") == "gait3"
        for index, normal in self._distributions(means):
            u = normal.rsample()
            log_jacobian = 2 * (torch.log(u.new_tensor(2.0)) - u - F.softplus(-2 * u))
            per_dimension = normal.entropy() + log_jacobian
            mask = torch.ones_like(per_dimension)
            if is_gait3:
                if index == 3:
                    mask[:, 1] = 0
                elif index in (1, 2) and gait_holding is not None:
                    mask[:, 3:6] *= ~gait_holding[:, None]
            else:
                if index == 1:
                    mask[:, 1] = 0
                if index == 0 and gait_holding is not None:
                    if self.mode_head is not None:
                        mask[:, 5:9] = 0
                        rolling = Categorical(logits=means[-1], validate_args=False).sample() == 0
                    else:
                        rolling = u[:, 8].tanh() > ROLL_THRESHOLD
                    mask[rolling, 4:8] = 0
                    mask[rolling, 9] = 0
                    mask[:, 4:10] *= ~gait_holding[:, None]
            conditional.append((per_dimension * mask).sum(-1) / mask.sum(-1))
        per_skill = torch.stack(conditional, -1) * active[:, None]
        return {
            "skill": categorical.entropy() * routing,
            "mode": (
                Categorical(logits=means[-1], validate_args=False).entropy()
                * categorical.probs[:, 0].detach()
                * ~gait_holding
                * active
            )
            if self.mode_head is not None
            else torch.zeros_like(logits[:, 0]),
            "routing": routing,
            "command": (categorical.probs.detach() * per_skill).sum(-1),
            "command_per_skill": per_skill,
        }
