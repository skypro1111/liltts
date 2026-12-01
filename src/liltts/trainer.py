"""Training of the acoustic model: schedules, one update, validation, checkpoints and the loop.

A run lives in one directory: config.json, recipe.json, metrics.jsonl, last.pt, numbered
copies step-<8 digits>.pt and inference.pt.
"""

import copy
import json
import math
import os
import time
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_

from .annotate import KNOWN_FRONTENDS
from .batching import VALIDATION_GROUP, add_data_flags, assemble, open_training_data, training_pool
from .checkpoint import FORMAT_VERSION
from .config import Config, data_config
from .critics import Critics, adversarial_loss, critic_loss, feature_matching_loss
from .objective import DEFAULT_WEIGHTS, TERMS, Draws, ModelSide, training_losses
from .records import file_hash
from .text import FRONTEND_IDENTITY, frontend_fingerprint

BETAS, EPSILON, WEIGHT_DECAY = (0.8, 0.99), 1e-8, 0.01
CRITIC_GRADIENT_LIMIT = 10.0
MODEL_PREFIX = "model."
VOICE_TABLES = ("model.text_stage.voice_table.weight", "model.frame_stage.voice_table.weight")
# Recipe members that are the flags of the same name, in the order they are recorded.
RECIPE_FLAGS = ("frames_per_batch", "batch_rows_limit", "learning_rate", "warmup_steps", "rate_half_life",
                "gradient_limit", "adversarial_from", "adversarial_share", "adversarial_fade_in", "matching_weight",
                "adversarial_factor_limit", "excerpt_samples", "excerpts_per_row", "recorded_only_steps",
                "recorded_fade_steps", "recorded_share_final", "balanced_rows", "validation_rows", "seed")
# Monitors reported by validation, each behind the prefix "validation_".
VALIDATION_MONITORS = ("pause_presence_accuracy", "pause_frames_ratio", "pitch_miss_semitones",
                       "pitch_variation_ratio", "loudness_variation_ratio", "voiced_flag_accuracy",
                       "total_frames_ratio", "total_frames_miss", "focus_accuracy")
ADDED_FREELY = ("voice_names", "style_names", "has_focus_word", "voiceless_style_names")
DEADLINE_REREAD_SECONDS = 30.0


# --- schedules: functions of the step of the update being made ------------------------------------

def learning_rate(step, base, warmup, half_life, started_at=0):
    """Warm-up counted from the step the run started at, halving by the absolute step."""
    return base * min(1.0, (step - started_at + 1) / max(warmup, 1)) * 0.5 ** (step / half_life)


def recorded_share(step, hold, ramp, final):
    """The probability that a row's acoustic stage is conditioned on the recorded prosody."""
    if step < hold:
        return 1.0
    return max(final, 1.0 - (1.0 - final) * (step - hold) / max(ramp, 1))


def adversarial_fade_in(step, start, ramp):
    return min(1.0, (step - start + 1) / max(ramp, 1))


# --- the recipe: everything about a run except its data and its length ----------------------------

def build_recipe(args):
    recipe = {name: getattr(args, name) for name in RECIPE_FLAGS}
    recipe["vowels_forced_voiced"] = not args.keep_recorded_voicing
    # Members that exist only under a condition: runs started before an option existed still compare equal.
    if args.oversample:
        recipe["oversample"] = {prefix: int(times) for prefix, times in args.oversample.items()}
    if args.bf16:
        recipe["bf16"] = True
    for name in ("styles", "focus", "strengths"):
        if getattr(args, name) is not None:
            recipe[name] = file_hash(getattr(args, name))
    recipe["loss_weights"] = {**DEFAULT_WEIGHTS, **{key: float(value) for key, value in args.loss_weights.items()}}
    recipe["started_from"] = None
    return recipe


# --- one update --------------------------------------------------------------------------------------

def excerpt_positions(samples, length, count, uniform=None):
    """(starts [B, count], sample indices [B, count * length]) of excerpts of ``length`` samples placed
    uniformly inside rows of ``samples`` [B] real samples. Excerpts of one row may overlap."""
    if uniform is None:
        uniform = torch.rand(samples.shape[0], count, device=samples.device)
    starts = (uniform * (samples - length + 1).unsqueeze(1)).long()     # float32 product, truncated
    return starts, excerpt_index(starts, length)


def excerpt_index(starts, length):
    return (starts.unsqueeze(-1) + torch.arange(length, device=starts.device)).flatten(1)


class Trainer:
    """The model side, the critics, their two optimisers and the step counter."""

    def __init__(self, config, recipe, device="cpu", tests=True, mixed=False):
        self.config, self.recipe, self.step = config, recipe, 0
        self.tests, self.mixed = tests, mixed
        self.side = ModelSide(config).to(device)        # drawn first, then the critics
        self.critics = Critics().to(device)
        self.optimizer = torch.optim.AdamW([tensor for _, tensor in self.side.ordered()], lr=recipe["learning_rate"],
                                           betas=BETAS, eps=EPSILON, weight_decay=WEIGHT_DECAY)
        self.critic_optimizer = torch.optim.AdamW(list(self.critics.parameters()), lr=recipe["learning_rate"],
                                                  betas=BETAS, eps=EPSILON, weight_decay=0.0)

    @property
    def device(self):
        return self.side.auxiliary_mel_readout.weight.device

    @property
    def started_at(self):
        """The step at which this run left another run's checkpoint; 0 for a run started from nothing."""
        origin = self.recipe["started_from"]
        return origin["step"] if origin else 0

    def rates(self):
        """(model-side rate, critic rate) of the update at the current step; the critics have no warm-up."""
        recipe = self.recipe
        return tuple(learning_rate(self.step, recipe["learning_rate"], warmup, recipe["rate_half_life"],
                                   self.started_at)
                     for warmup in (recipe["warmup_steps"], 1))

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.mixed and self.device.type == "cuda")

    def critic_step(self, recorded, generated):
        """One update of the critics on excerpts [n, length]; returns their loss as it was before the
        update."""
        self.critic_optimizer.zero_grad(set_to_none=True)
        with self._autocast():
            loss = critic_loss(self.critics(recorded)[0], self.critics(generated.detach())[0])
        loss.backward()
        clip_grad_norm_(self.critics.parameters(), CRITIC_GRADIENT_LIMIT, error_if_nonfinite=self.tests)
        self.critic_optimizer.step()
        return loss.detach()

    def adversarial_term(self, outcome, recorded, generated, index, trace=None):
        """The critics' judgement of the generated excerpts, scaled so that inside the excerpts its
        gradient at the waveform is a fixed share of the reconstruction terms' gradient there.

        Fixed weights cannot balance the two: unscaled, the adversarial gradient is a small
        fraction of the spectral one. Returns (the term before scaling, its factor, values for the log).
        """
        recipe = self.recipe
        self.critics.requires_grad_(False)      # constants here: nothing accumulates in them
        try:
            with self._autocast():
                with torch.no_grad():
                    _, recorded_features = self.critics(recorded)
                scores, features = self.critics(generated)
                adversarial = adversarial_loss(scores)
                matching = feature_matching_loss(recorded_features, features)
                term = adversarial + recipe["matching_weight"] * matching
        finally:
            self.critics.requires_grad_(True)
        # A sample covered by two excerpts counts twice in both norms.
        pull, push = (torch.autograd.grad(value, outcome.waveform, retain_graph=True)[0].gather(1, index).norm()
                      for value in (outcome.reconstruction, term))
        fade = adversarial_fade_in(self.step, recipe["adversarial_from"], recipe["adversarial_fade_in"])
        factor = (recipe["adversarial_share"] * fade * pull / push.clamp(min=1e-12)) \
            .clamp(max=recipe["adversarial_factor_limit"])
        if trace is not None:
            trace.update(adversarial_part=term.detach(), reconstruction_gradient_norm=pull,
                         adversarial_gradient_norm=push, adversarial_fade_in=fade)
        return term, factor, {"adversarial": adversarial.detach(), "feature_distance": matching.detach(),
                              "adversarial_factor": factor}

    def update(self, batch, draws=None, row_frames=None, trace=None):
        """One update at the current step, in the model side's current mode; the step then advances.

        ``row_frames`` are the rows' frame counts as plain integers when the caller has them
        (otherwise they are fetched from the device). ``draws`` fixes random choices and ``trace``
        (a dictionary) collects intermediate values, so that an update can be checked piece by piece.
        """
        recipe, draws = self.recipe, draws or Draws()
        row_frames = batch["frames_per_row"].tolist() if row_frames is None else row_frames
        rate, critic_rate = self.rates()
        for optimizer, value in ((self.optimizer, rate), (self.critic_optimizer, critic_rate)):
            for group in optimizer.param_groups:
                group["lr"] = value
        self.optimizer.zero_grad(set_to_none=True)
        share = recorded_share(self.step, recipe["recorded_only_steps"], recipe["recorded_fade_steps"],
                               recipe["recorded_share_final"])
        outcome = training_losses(self.side, batch, share, recipe["loss_weights"], True, self.tests, draws,
                                  self.mixed)
        result, loss = dict(outcome.values), outcome.loss

        if self.step >= recipe["adversarial_from"]:
            shift = self.config.frame_shift_samples
            length = min(recipe["excerpt_samples"], min(row_frames) * shift)
            starts = draws.excerpt_starts
            if starts is None:
                starts, index = excerpt_positions(batch["frames_per_row"] * shift, length,
                                                  recipe["excerpts_per_row"])
            else:
                index = excerpt_index(starts, length)
            generated = outcome.waveform.gather(1, index).view(-1, length)      # rows first, then excerpts
            recorded = batch["waveform"].gather(1, index).view(-1, length)
            result["critic_loss"] = self.critic_step(recorded, generated)
            # Judged by the critics as they are after their own update.
            term, factor, values = self.adversarial_term(outcome, recorded, generated, index, trace)
            result.update(values)
            loss = loss + factor.detach() * term
            if trace is not None:
                trace.update(excerpt_length=length, excerpt_starts=starts, excerpt_index=index,
                             generated_excerpts=generated.detach(), recorded_excerpts=recorded)

        loss.backward()
        tensors = [tensor for _, tensor in self.side.ordered()]
        norm = clip_grad_norm_(tensors, recipe["gradient_limit"], error_if_nonfinite=self.tests)
        self.optimizer.step()
        if trace is not None:
            trace.update(outcome=outcome, learning_rate=rate, critic_learning_rate=critic_rate, recorded_share=share)
        result.update(loss=loss.detach(), gradient_norm=norm, frames_seen=sum(row_frames),
                      rows_seen=len(row_frames))
        self.step += 1
        return result

    def state(self):
        """The part of a training checkpoint that does not depend on the data."""
        def held(pairs):
            return {name: tensor.detach().clone() for name, tensor in pairs}

        return {"config": self.config.to_dict(), "step": self.step, "recipe": self.recipe,
                "model_side_tensors": held(self.side.ordered()),
                "critic_tensors": held(self.critics.named_parameters()),
                # Copies: the library hands out, and takes in, the very tensors it keeps updating.
                "model_side_optimizer_state": copy.deepcopy(self.optimizer.state_dict()),
                "critic_optimizer_state": copy.deepcopy(self.critic_optimizer.state_dict())}

    def restore(self, state):
        """Take tensors, optimiser states and step from a checkpoint of exactly this model."""
        try:
            self.side.load_state_dict(state["model_side_tensors"], strict=True)
            self.critics.load_state_dict(state["critic_tensors"], strict=True)
        except RuntimeError as error:
            raise ValueError(f"the tensors of the checkpoint do not fit the configuration: {error}") from None
        self.optimizer.load_state_dict(copy.deepcopy(state["model_side_optimizer_state"]))
        self.critic_optimizer.load_state_dict(copy.deepcopy(state["critic_optimizer_state"]))
        self.step = state["step"]


def plain(result):
    """The values of an update as Python numbers."""
    return {key: value if isinstance(value, int) else float(value) for key, value in result.items()}


# --- validation ----------------------------------------------------------------------------------------

@torch.no_grad()
def validate(side, dataset, rows, weights, group=VALIDATION_GROUP):
    """Measurements on ``rows`` of ``dataset`` in evaluation mode -> {"validation_...": number}.

    Rows are taken shortest first in groups; every group is run twice, conditioned on the
    recording and on the model's own prosody. Each number is a mean of per-group values
    weighted by group size, so other groupings give close but different numbers. The noise
    of the waveform stage is drawn afresh: the spectral numbers vary from call to call.
    """
    device = side.auxiliary_mel_readout.weight.device
    side.eval()
    order = sorted(rows, key=dataset.frames.__getitem__)
    sums = {}
    for start in range(0, len(order), group):
        examples = [dataset[index] for index in order[start:start + group]]
        batch = assemble(examples, device)
        forced, free = (training_losses(side, batch, share, weights, random_phase=False).values for share in (1.0, 0.0))
        values = {"given_prosody_mel_bands": forced["mel_bands"], "given_prosody_spectrum": forced["spectrum"],
                  "predicted_mel_bands": free["mel_bands"], "predicted_spectrum": free["spectrum"],
                  "timing": free["timing"],
                  **{key: free[key] for key in VALIDATION_MONITORS if key in free}}
        for key, value in values.items():
            sums[key] = sums.get(key, 0.0) + float(value) * len(examples)
    side.train()
    return {f"validation_{key}": value / len(order) for key, value in sums.items()}


# --- checkpoints -----------------------------------------------------------------------------------------

def save_atomically(value, path):
    """Under its final name a file is always complete."""
    temporary = f"{path}.tmp"
    torch.save(value, temporary)
    os.replace(temporary, path)


def write_text_atomically(path, text):
    temporary = f"{path}.tmp"
    Path(temporary).write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def training_checkpoint(trainer, data):
    """Everything needed to continue the run, as tensors and plain values."""
    state = trainer.state()
    sampler = data.sampler.state()
    return {"format_version": FORMAT_VERSION, "config": state["config"],
            "frontend": frontend_fingerprint(),         # the plain fingerprint, not the record of a container
            "annotation": data.train.annotation_fingerprint, "step": state["step"],
            "datasets": [data.train.dataset_fingerprint, data.validation.dataset_fingerprint],
            "recipe": state["recipe"], "model_side_tensors": state["model_side_tensors"],
            "critic_tensors": state["critic_tensors"],
            "model_side_optimizer_state": state["model_side_optimizer_state"],
            "critic_optimizer_state": state["critic_optimizer_state"],
            "batch_sampler_state": {"generator_state": sampler["generator"], "pending_batches": sampler["pending"]},
            "cpu_random_state": torch.get_rng_state(),
            "cuda_random_states": torch.cuda.get_rng_state_all() if trainer.device.type == "cuda" else None}


def read_training_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    version = checkpoint.get("format_version") if isinstance(checkpoint, dict) else None
    if version != FORMAT_VERSION or "model_side_tensors" not in checkpoint:
        raise ValueError(f"{path}: not a training checkpoint of format {FORMAT_VERSION}; it cannot be resumed "
                         f"or continued")
    return checkpoint


def inference_container(checkpoint):
    """The container the inference side loads, made from a training checkpoint: the acoustic model
    alone, without the auxiliary read-out, the critics, the optimiser states and the recipe."""
    if checkpoint.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"checkpoint format {checkpoint.get('format_version')!r}, expected {FORMAT_VERSION}")
    if checkpoint["frontend"] not in KNOWN_FRONTENDS:
        raise ValueError("the checkpoint was trained with another text front end")
    return {"format_version": FORMAT_VERSION, "config": checkpoint["config"], "step": checkpoint["step"],
            "frontend": dict(FRONTEND_IDENTITY, fingerprint=frontend_fingerprint()),
            "annotation": checkpoint["annotation"],
            "model": {name[len(MODEL_PREFIX):]: tensor.detach().cpu()
                      for name, tensor in checkpoint["model_side_tensors"].items() if name.startswith(MODEL_PREFIX)}}


def _check_origin(checkpoint, data, hint):
    if checkpoint["frontend"] not in KNOWN_FRONTENDS or checkpoint["annotation"] != data.train.annotation_fingerprint:
        raise ValueError(f"the checkpoint belongs to another text front end or to other annotations; {hint}")


def resume(trainer, data, checkpoint):
    """Continue the run a checkpoint belongs to: same configuration, recipe and data, or an error."""
    _check_origin(checkpoint, data, "start a new run from it with --start-from and --other-data")
    if checkpoint["config"] != trainer.config.to_dict():
        raise ValueError("the configuration differs from the one the checkpoint was trained with")
    trainer.recipe["started_from"] = checkpoint["recipe"]["started_from"]
    datasets = [data.train.dataset_fingerprint, data.validation.dataset_fingerprint]
    if checkpoint["datasets"] != datasets or checkpoint["recipe"] != trainer.recipe:
        changed = sorted(key for key in set(checkpoint["recipe"]) | set(trainer.recipe)
                         if checkpoint["recipe"].get(key) != trainer.recipe.get(key))
        raise ValueError(f"the data or the recipe differ from the checkpoint's (recipe members: "
                         f"{', '.join(changed) or 'none'}); a changed run starts anew with --start-from")
    trainer.restore(checkpoint)
    sampler = checkpoint["batch_sampler_state"]
    data.sampler.restore({"generator": sampler["generator_state"].cpu(), "pending": sampler["pending_batches"]})
    torch.set_rng_state(checkpoint["cpu_random_state"].cpu())
    if trainer.device.type == "cuda" and checkpoint["cuda_random_states"] is not None:
        torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_random_states"]])


def load_tolerantly(side, stored):
    """Copy what a checkpoint of a smaller or older model side has into ``side``.

    A tensor that grew keeps its fresh values outside the block the old tensor fills. Returns
    the names that grew, that are new, and that the checkpoint has in vain.
    """
    grown, new = [], []
    with torch.no_grad():
        for name, tensor in side.ordered():
            old = stored.get(name)
            if old is None:
                new.append(name)
            elif old.shape == tensor.shape:
                tensor.copy_(old)
            elif old.dim() == tensor.dim() and all(a <= b for a, b in zip(old.shape, tensor.shape)):
                tensor[tuple(slice(size) for size in old.shape)] = old
                grown.append(name)
            else:
                raise ValueError(f"{name}: the checkpoint has shape {list(old.shape)}, the model {list(tensor.shape)}")
    names = {name for name, _ in side.ordered()}
    return {"grown": grown, "new": new, "dropped": sorted(set(stored) - names)}


def branch(trainer, data, checkpoint, other_data=False, new_voices_from=None):
    """Start a new run from another run's checkpoint: the step and what fits are carried over,
    the data order, the random streams and the recipe start afresh. Returns nothing; the
    history is recorded in the recipe."""
    if not other_data:
        _check_origin(checkpoint, data, "pass --other-data to continue on other annotations")
    old, new = checkpoint["config"], trainer.config.to_dict()

    def rest(config):
        return {key: value for key, value in config.items() if key not in ADDED_FREELY}

    def extends(key):
        former = list(old.get(key, ()))
        return list(new.get(key, ()))[:len(former)] == former

    if rest(old) != rest(new) or not extends("voice_names") or not extends("style_names") \
            or (old.get("has_focus_word", False) and not new.get("has_focus_word", False)):
        raise ValueError("a new run may only add voices and styles after the existing ones, and the focus stage")

    stored = checkpoint["model_side_tensors"]
    loaded = load_tolerantly(trainer.side, stored)
    added = new["voice_names"][len(old["voice_names"]):]
    if added:
        donors = [] if new_voices_from is None else [name.strip() for name in new_voices_from.split(",")]
        unknown = [name for name in donors if name not in old["voice_names"]]
        if unknown or len(donors) not in (0, 1, len(added)):
            raise ValueError(f"--new-voices-from names no, one or {len(added)} of the voices "
                             f"{', '.join(old['voice_names'])}")
        tensors = dict(trainer.side.ordered())
        with torch.no_grad():
            for name in VOICE_TABLES:
                former = stored[name].clone()
                for number in range(len(added)):
                    row = former[old["voice_names"].index(donors[number % len(donors)])] if donors else former.mean(0)
                    tensors[name][len(former) + number] = row
        loaded["new_voices"] = {"names": added, "from": new_voices_from if donors else "average"}

    # Untrained critics would hand full-strength gradients to a model that is already good.
    loaded["critics"] = checkpoint["step"] > checkpoint["recipe"]["adversarial_from"]
    if loaded["critics"]:
        trainer.critics.load_state_dict(checkpoint["critic_tensors"], strict=True)
        trainer.critic_optimizer.load_state_dict(copy.deepcopy(checkpoint["critic_optimizer_state"]))
    loaded["optimizer"] = not (loaded["grown"] or loaded["new"] or loaded["dropped"])
    if loaded["optimizer"]:
        trainer.optimizer.load_state_dict(copy.deepcopy(checkpoint["model_side_optimizer_state"]))
    trainer.step = checkpoint["step"]
    record = {"step": checkpoint["step"], "recipe": checkpoint["recipe"], "datasets": checkpoint["datasets"],
              "loaded": loaded}
    if other_data:
        record.update(frontend=checkpoint["frontend"], annotation=checkpoint["annotation"])
    trainer.recipe["started_from"] = record


# --- the command -------------------------------------------------------------------------------------------

def add_arguments(parser):
    add_data_flags(parser)
    add = parser.add_argument
    add("--output", required=True, help="directory of the run")
    add("--device", default="cuda")
    add("--steps", type=int, default=100000, help="the step at which training ends (a total)")
    add("--learning-rate", type=float, default=3e-4)
    add("--warmup-steps", type=int, default=1000, help="steps of the linear warm-up")
    add("--rate-half-life", type=float, default=100000, help="steps in which the rate halves")
    add("--gradient-limit", type=float, default=10.0, help="limit of the gradient norm of the model side")
    add("--loss-weights", type=json.loads, default={},
        help="JSON object of loss weights, keys: " + ", ".join(TERMS))
    add("--adversarial-from", type=int, default=8000, help="first step with critics")
    add("--adversarial-share", type=float, default=0.7,
        help="size of the adversarial gradient at the waveform relative to the reconstruction terms'")
    add("--adversarial-fade-in", type=int, default=3000, help="steps over which the adversarial term fades in")
    add("--matching-weight", type=float, default=30.0, help="weight of feature matching inside the adversarial term")
    add("--adversarial-factor-limit", type=float, default=2000.0, help="upper bound of the adaptive factor")
    add("--excerpt-samples", type=int, default=8192, help="largest excerpt the critics see")
    add("--excerpts-per-row", type=int, default=2, help="excerpts per row")
    add("--recorded-only-steps", type=int, default=3000, help="steps with recorded conditioning only")
    add("--recorded-fade-steps", type=int, default=7000, help="steps of the descent to --recorded-share-final")
    add("--recorded-share-final", type=float, default=0.0, help="share of rows that keep recorded conditioning")
    add("--checkpoint-every", type=int, default=1000)
    add("--milestone-every", type=int, default=10000, help="interval of the numbered checkpoints")
    add("--report-every", type=int, default=10)
    add("--time-limit", type=float, default=3600, help="wall time of this invocation, in seconds")
    add("--budget-file", help='JSON file {"deadline": seconds since the epoch}')
    add("--budget-margin", type=float, default=300, help="seconds kept free before the deadline")
    add("--resume", help="training checkpoint of this run to continue")
    add("--start-from", help="training checkpoint of another run to start from")
    add("--other-data", action="store_true", help="with --start-from: the checkpoint comes from other annotations")
    add("--new-voices-from", help="with --start-from: old voice(s) the added voices start from, comma-separated")
    add("--halt-file", help="training saves and exits once this file exists")
    add("--bf16", action="store_true", help="mixed precision on a CUDA device")
    add("--compile", action="store_true", help="accepted and ignored: nothing is compiled")
    add("--lazy-checks", action="store_true", help="skip the per-step checks that wait for the device")
    add("--max-parameters", type=int, default=5_000_000, help="largest acoustic model that is accepted")


def check_arguments(args, parser):
    for name in ("steps", "frames_per_batch", "batch_rows_limit", "checkpoint_every", "milestone_every",
                 "report_every", "excerpts_per_row", "adversarial_fade_in"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    for name in ("time_limit", "learning_rate", "rate_half_life"):
        if not getattr(args, name) > 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 0 <= args.recorded_share_final <= 1:
        parser.error("--recorded-share-final must lie between 0 and 1")
    if not isinstance(args.loss_weights, dict) or set(args.loss_weights) - set(TERMS):
        parser.error(f"--loss-weights is a JSON object with keys out of {', '.join(TERMS)}")
    for name in ("adversarial_share", "matching_weight", "adversarial_factor_limit"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must not be negative")
    if args.resume and args.start_from:
        parser.error("--resume and --start-from exclude each other")


class Deadline:
    """An absolute time limit kept in a file, so that it can be moved while training runs."""

    def __init__(self, path, margin):
        self.path, self.margin, self.read_at = path, margin, time.monotonic()
        self.value = None if path is None else self._read()     # an unreadable file is an error at the start
        if self.value is not None and time.time() >= self.value:
            raise RuntimeError(f"the deadline {self.value + margin} (less {margin} seconds) has passed already")

    def _read(self):
        with open(self.path, encoding="utf-8") as handle:
            return float(json.load(handle)["deadline"]) - self.margin

    def passed(self):
        if self.path is None:
            return False
        if time.monotonic() - self.read_at >= DEADLINE_REREAD_SECONDS:
            self.read_at = time.monotonic()
            try:
                self.value = self._read()
            except (OSError, ValueError, KeyError, TypeError):
                pass        # keep the last valid deadline
        return time.time() >= self.value


def say(record, out=None):
    print(json.dumps(record), file=out, flush=True)


def main(args, out=None):
    """The training command; returns 0 when the run reached its last step or was halted by a limit."""
    deadline = Deadline(args.budget_file, args.budget_margin)
    # The data tools' reading of the file skips the rules of the waveform part; a model needs them.
    config = Config.from_dict(data_config(args.config).to_dict())
    if not config.source_filter:
        raise ValueError("the trainer fits the acoustic model through the source-filter stage only")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data = open_training_data(config, args.train, args.validation, args.styles, args.focus, args.strengths,
                              args.balanced_rows, args.oversample, args.frames_per_batch, args.batch_rows_limit,
                              args.validation_rows, args.seed, args.keep_recorded_voicing, preload=False)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f"{output} is not empty; continue its run with --resume")
    if args.oversample:
        rows = len(training_pool(data.train, args.balanced_rows))
        say({"oversample": args.oversample, "rows": rows, "added draws": len(data.pool) - rows}, out)
    if not args.lazy_read:
        data.train.warm_up(data.pool)
        data.validation.warm_up(data.validation_subset)

    trainer = Trainer(config, build_recipe(args), args.device, tests=not args.lazy_checks, mixed=args.bf16)
    inference_parameters = sum(tensor.numel() for tensor in trainer.side.model.parameters())
    if inference_parameters > args.max_parameters:
        raise ValueError(f"the acoustic model holds {inference_parameters} values, more than --max-parameters "
                         f"{args.max_parameters}")
    if args.resume:
        resume(trainer, data, read_training_checkpoint(args.resume, args.device))
    elif args.start_from:
        branch(trainer, data, read_training_checkpoint(args.start_from, args.device), args.other_data,
               args.new_voices_from)
    if trainer.step >= args.steps:
        raise ValueError(f"the run is at step {trainer.step} already; --steps {args.steps} leaves nothing to do")

    output.mkdir(parents=True, exist_ok=True)
    datasets = [data.train.dataset_fingerprint, data.validation.dataset_fingerprint]
    write_text_atomically(output / "config.json", json.dumps(config.to_dict(), indent=2) + "\n")
    write_text_atomically(output / "recipe.json", json.dumps(
        {**trainer.recipe, "annotation": data.train.annotation_fingerprint, "frontend": frontend_fingerprint(),
         "train_utterances": len(data.pool), "datasets": datasets}, indent=2) + "\n")
    training_only = sum(tensor.numel() for tensor in trainer.side.auxiliary_mel_readout.parameters()) \
        + sum(tensor.numel() for tensor in trainer.critics.parameters())
    say({"inference_parameters": inference_parameters, "training_only_parameters": training_only,
         "train_utterances": len(data.pool), "start_step": trainer.step, "branched": bool(args.start_from),
         "resumed": bool(args.resume)}, out)

    def numbered(step):
        return output / f"step-{step:08d}.pt"

    trainer.side.train()
    started = time.monotonic()
    adversarial_from = trainer.recipe["adversarial_from"]
    shift, rate = config.frame_shift_samples, config.sampling_rate_hz
    if trainer.step == adversarial_from and not args.resume:
        save_atomically(training_checkpoint(trainer, data), numbered(trainer.step))    # the last state without critics

    window, window_started = [], time.monotonic()
    while True:
        examples = data.next_examples()
        row_frames = [len(example["mel_frames"]) for example in examples]
        window.append(trainer.update(assemble(examples, trainer.device), row_frames=row_frames))
        step = trainer.step
        halt = time.monotonic() - started >= args.time_limit or step == args.steps or deadline.passed() \
            or (args.halt_file is not None and os.path.exists(args.halt_file))
        keep = step == adversarial_from or step % args.milestone_every == 0
        save = step % args.checkpoint_every == 0 or halt or keep
        if step % args.report_every == 0 or save:
            if trainer.device.type == "cuda":
                torch.cuda.synchronize()        # so that the timings are real
            seconds = max(time.monotonic() - window_started, 1e-9)
            sums = {}
            for result in window:
                for key, value in result.items():
                    sums[key] = sums.get(key, 0.0) + float(value)
            # A value present in only part of the window is still divided by all its updates.
            record = {key: value if key in ("frames_seen", "rows_seen") else value / len(window)
                      for key, value in sums.items()}
            if not math.isfinite(record["gradient_norm"]):
                raise RuntimeError(f"the gradient is not finite at step {step}; resume from the last checkpoint")
            record.update(step=step, elapsed_seconds=time.monotonic() - started,
                          steps_per_second=len(window) / seconds,
                          audio_seconds_per_second=sums["frames_seen"] * shift / rate / seconds,
                          learning_rate=trainer.optimizer.param_groups[0]["lr"])
            if save:
                record.update(validate(trainer.side, data.validation, data.validation_subset,
                                       trainer.recipe["loss_weights"]))
                checkpoint = training_checkpoint(trainer, data)     # taken after validation drew its numbers
                save_atomically(checkpoint, output / "last.pt")
                save_atomically(inference_container(checkpoint), output / "inference.pt")
                if keep:
                    save_atomically(checkpoint, numbered(step))
            with open(output / "metrics.jsonl", "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            say(record, out)
            window, window_started = [], time.monotonic()
        if halt:
            return 0
