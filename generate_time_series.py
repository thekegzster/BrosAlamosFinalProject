import math
import sys
import warnings
import torch
from tqdm import tqdm
from .basis_functions import BasisSetConfig, get_basis_generators
from dataclasses import dataclass
from typing import Literal


# ---------------------------------------------------------------------------
# The three ways to decide WHICH basis functions go into each shock.
# Pick one with ShockGenerationConfig(mode=...).
#
#   "random"   (original behavior)
#       Each shock gets a random number of bases (1 to max_bases_per_shock).
#       Every basis is drawn independently with the given probabilities, so a
#       (0.25, 0.25, 0.25, 0.25) shock with 8 bases might get 3/1/2/2.
#
#   "fixed"
#       Every shock gets exactly fixed_bases_per_shock bases (default 8), split
#       EXACTLY by the proportions. (0.25, 0.25, 0.25, 0.25) -> 2 of each type
#       in every shock. Proportions must be multiples of 1/8 (so 0.25 buckets
#       always work).
#
#   "balanced"
#       Each shock gets a random number of bases (1 to max_bases_per_shock),
#       split as evenly as possible by the proportions. Whole-number parts are
#       given exactly; leftover bases are handed out at random.
#       (0.25, 0.25, 0.25, 0.25) with 10 bases -> 2 of each, then 2 randomly
#       chosen types get a third. With 8 bases it matches "fixed".
# ---------------------------------------------------------------------------
GenerationMode = Literal["random", "fixed", "balanced"]


@dataclass(frozen=True)
class ShockGenerationResult:
    shocks: torch.Tensor
    normalizing_factor: torch.Tensor | None
    # How many bases of each type went into each shock: shape (num_shocks, n_bases),
    # columns in the same order as basis_config.names.
    basis_counts: torch.Tensor | None = None


@dataclass(frozen=True)
class ShockGenerationConfig:
    num_shocks: int = 10_000
    max_bases_per_shock: int = 10
    normalize: bool = True
    return_normalizing_factor: bool = False
    batch_size: int = 64
    start_frac_range: tuple[float, float] = (0.0, 0.75)
    mode: GenerationMode = "random"      # "random", "fixed", or "balanced" (see above)
    fixed_bases_per_shock: int = 8       # only used when mode="fixed"


@torch.no_grad()
def generate_shocks(
    generation_config: ShockGenerationConfig,
    basis_config: BasisSetConfig,
    *,
    verbose: bool = True,
) -> ShockGenerationResult:
    """Generate synthetic shock time series from a configured basis set.

    Basis-specific settings are resolved before this function is called and
    supplied through ``basis_config``. This function is responsible only for
    sampling, basis generation, accumulation, and optional normalization.
    """
    generator_config = basis_config.generator
    device = generator_config.device
    ts_length = generator_config.ts_length
    num_shocks = generation_config.num_shocks

    generators = get_basis_generators(
        basis_config.names,
        config=generator_config,
        basis_options=basis_config.options,
    )

    n_bases = len(generators)
    if n_bases == 0:
        raise ValueError("basis_config must resolve to at least one generator.")

    probabilities = _resolve_probabilities(
        basis_config.probabilities,
        n_bases=n_bases,
        device=device,
    )

    mode = generation_config.mode
    if mode not in ("random", "fixed", "balanced"):
        raise ValueError(
            f"mode must be 'random', 'fixed', or 'balanced', got {mode!r}."
        )

    # How many bases each shock gets.
    if mode == "fixed":
        bases_per_shock = torch.full(
            (num_shocks,),
            generation_config.fixed_bases_per_shock,
            device=device,
            dtype=torch.long,
        )
    else:  # "random" and "balanced": random count from 1 to max_bases_per_shock
        bases_per_shock = torch.randint(
            1,
            generation_config.max_bases_per_shock + 1,
            (num_shocks,),
            device=device,
        )
    total_bases = int(bases_per_shock.sum())

    start_indices = _sample_start_indices(
        bases_per_shock,
        total_bases=total_bases,
        ts_length=ts_length,
        start_frac_range=generation_config.start_frac_range,
        device=device,
    )

    # Which type each basis is.
    if mode == "random":
        # Original behavior: every basis drawn independently.
        basis_choices = torch.multinomial(
            probabilities,
            total_bases,
            replacement=True,
        )
    else:
        # "fixed" and "balanced": split each shock's bases by the proportions.
        basis_choices = _proportional_basis_choices(
            bases_per_shock,
            probabilities,
            require_exact=(mode == "fixed"),
        ).to(device)
    shock_indices = (
        torch.arange(num_shocks, device=device)
        .repeat_interleave(bases_per_shock)
        .cpu()
    )

    # Accumulation remains on the CPU to preserve the existing behavior and
    # avoid retaining every generated basis batch on the model device.
    time_series = torch.zeros(
        (num_shocks, ts_length),
        dtype=torch.float,
    )

    progress = tqdm(
        total=math.ceil(total_bases / generation_config.batch_size),
        desc="Generating time series",
        ascii=True,
        unit="batch",
        unit_scale=True,
        file=sys.stdout,
        dynamic_ncols=True,
        mininterval=0.5,
        disable=not verbose,
    )

    try:
        for generator_index, generator in enumerate(generators):
            selected_indices = torch.nonzero(
                basis_choices == generator_index,
                as_tuple=False,
            ).flatten().cpu()

            if not selected_indices.numel():
                continue

            selected_start_indices = start_indices[selected_indices]
            selected_shock_indices = shock_indices[selected_indices]

            for start_chunk, shock_chunk in zip(
                selected_start_indices.split(generation_config.batch_size, dim=0),
                selected_shock_indices.split(generation_config.batch_size, dim=0),
            ):
                generated_bases = generator(start_chunk).cpu()
                time_series.index_add_(0, shock_chunk, generated_bases)
                progress.update(1)
    finally:
        progress.close()

    # Count of each basis type in each shock (handy for checking the mode).
    basis_counts = torch.zeros((num_shocks, n_bases), dtype=torch.long)
    basis_counts.index_put_(
        (shock_indices, basis_choices.cpu()),
        torch.ones(total_bases, dtype=torch.long),
        accumulate=True,
    )

    if not generation_config.normalize:
        return ShockGenerationResult(
            shocks=time_series,
            normalizing_factor=None,
            basis_counts=basis_counts,
        )

    normalizing_factor = time_series.abs().amax(dim=-1, keepdim=True)
    normalizing_factor.masked_fill_(normalizing_factor == 0, 1.0)
    time_series = time_series / normalizing_factor

    if generation_config.return_normalizing_factor:
        return ShockGenerationResult(
            shocks=time_series,
            normalizing_factor=normalizing_factor,
            basis_counts=basis_counts,
        )

    return ShockGenerationResult(
        shocks=time_series,
        normalizing_factor=None,
        basis_counts=basis_counts,
    )


def _proportional_basis_choices(
    bases_per_shock: torch.Tensor,
    probabilities: torch.Tensor,
    *,
    require_exact: bool,
) -> torch.Tensor:
    """Basis type for every basis, split by proportion within each shock.

    For a shock with n bases, type i gets floor(p_i * n) bases. Any bases left
    over are given to distinct types at random, where each type's chance of
    an extra equals its leftover fraction (p_i * n - floor(p_i * n)). So the
    average mix over many shocks is exactly the requested proportions.

    Types are shuffled within each shock so same-type bases don't sit next to
    each other (consecutive bases can share a start time).

    require_exact=True ("fixed" mode) raises an error if p_i * n is not a
    whole number for every type, so nothing is left to chance.
    """
    p = torch.as_tensor(probabilities, dtype=torch.float64).cpu()
    p = p / p.sum()
    n_types = len(p)

    if require_exact:
        for n in bases_per_shock.unique().tolist():
            target = p * n
            if (target - target.round()).abs().max() > 1e-6:
                raise ValueError(
                    f"mode='fixed' with {n} bases per shock needs proportions "
                    f"that are multiples of 1/{n}, got {p.tolist()}."
                )

    choices = []
    for n in bases_per_shock.tolist():
        target = p * n
        counts = torch.floor(target + 1e-9).long()
        n_left_over = n - int(counts.sum())
        if n_left_over > 0:
            leftover_frac = (target - counts).clamp_min(0)
            counts += _pick_extra_types(leftover_frac, n_left_over)
        shock_choices = torch.repeat_interleave(torch.arange(n_types), counts)
        choices.append(shock_choices[torch.randperm(n)])

    return torch.cat(choices)


def _pick_extra_types(fractions: torch.Tensor, k: int) -> torch.Tensor:
    """Pick k DIFFERENT types; type i is picked with probability fractions[i].

    fractions are each in [0, 1) and add up to k. Method: shuffle the types,
    lay their fractions end to end on a line of length k, and drop k evenly
    spaced points (1 apart) starting at a random offset. Each point lands in
    one type's segment; no segment is longer than 1, so no type is hit twice.
    """
    order = torch.randperm(len(fractions))
    edges = torch.cumsum(fractions[order], dim=0)
    points = torch.rand((), dtype=edges.dtype) + torch.arange(k, dtype=edges.dtype)
    hit = torch.searchsorted(edges, points, right=True).clamp_(max=len(edges) - 1)
    extra = torch.zeros(len(fractions), dtype=torch.long)
    extra[order[hit]] = 1
    return extra



def _resolve_probabilities(
    probabilities,
    *,
    n_bases: int,
    device,
) -> torch.Tensor:
    """Validate basis-selection weights while preserving existing semantics."""
    if probabilities is None:
        return torch.ones(n_bases, device=device).div_(n_bases)

    probabilities = torch.as_tensor(probabilities)

    if probabilities.ndim != 1 or probabilities.shape[0] != n_bases:
        raise ValueError(
            "There must be one probability for each basis generator, but got "
            f"{probabilities.numel()} probabilities for {n_bases} generators."
        )

    if torch.any(probabilities < 0):
        raise ValueError("Basis probabilities must be nonnegative.")

    if probabilities.sum() <= 0:
        raise ValueError("At least one basis probability must be positive.")

    if probabilities.sum() != 1:
        warnings.warn(
            "Basis probabilities do not sum to 1. torch.multinomial will "
            "treat them as relative weights.",
            stacklevel=2,
        )

    return probabilities


def _sample_start_indices(
    bases_per_shock: torch.Tensor,
    *,
    total_bases: int,
    ts_length: int,
    start_frac_range: tuple[float, float],
    device,
) -> torch.Tensor:
    """Sample starts, allowing consecutive bases to reuse a prior start."""
    offsets = torch.cumsum(bases_per_shock, dim=-1).sub_(bases_per_shock)
    flat_indices = torch.arange(total_bases, device=device)
    sticky_indices = torch.full((total_bases,), -1, device=device)

    random_start_indices = (
        torch.empty(total_bases, device=device)
        .uniform_(*start_frac_range)
        .mul_(ts_length)
    )

    use_new_start = torch.rand(total_bases, device=device) < 0.5
    use_new_start[offsets] = True

    selected_start_positions = torch.where(
        use_new_start,
        flat_indices,
        sticky_indices,
    )
    start_lookup_indices, _ = torch.cummax(selected_start_positions, dim=0)

    # These remain floating-point sample indices to preserve the previous
    # sub-sample start behavior. BasisGenerator converts them to seconds.
    return random_start_indices[start_lookup_indices].unsqueeze(1)
