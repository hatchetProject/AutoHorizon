import logging
import math
import os
import sys
import random
import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F  # noqa: N812
import numpy as np

import openpi.models.gemma as _gemma
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
import openpi.models_pytorch.preprocessing_pytorch as _preprocessing
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

GET_ATTN_MAP = False

def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        # needed for some CUDA kernels
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    except Exception:
        pass


def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "cpu":
        # CPU doesn't support bfloat16, use float32 instead
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: torch.tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction

    # Compute the outer product
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


def make_att_2d_masks(pad_masks, att_masks):
    """Copied from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` int[B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: int32[B, N] mask that's 1 where previous tokens cannot depend on
        it and 0 where it shares the same attention mask as the previous token.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


class PI0Pytorch(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.pi05 = config.pi05

        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, True] if self.pi05 else [False, False],
            precision=config.dtype,
        )

        self.action_in_proj = nn.Linear(32, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, 32)

        if self.pi05:
            self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
            self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)
        else:
            self.state_proj = nn.Linear(32, action_expert_config.width)
            self.action_time_mlp_in = nn.Linear(2 * action_expert_config.width, action_expert_config.width)
            self.action_time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)

        torch.set_float32_matmul_precision("high")
        self.sample_actions = torch.compile(self.sample_actions, mode="max-autotune")

        # Initialize gradient checkpointing flag
        self.gradient_checkpointing_enabled = False

        msg = "transformers_replace is not installed correctly. Please install it with `uv pip install transformers==4.53.2` and `cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/`."
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

        set_global_seed(0)

        self.count = 0


    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for memory optimization."""
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True

        logging.info("Enabled gradient checkpointing for PI0Pytorch model")

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False

        logging.info("Disabled gradient checkpointing for PI0Pytorch model")

    def is_gradient_checkpointing_enabled(self):
        """Check if gradient checkpointing is enabled."""
        return self.gradient_checkpointing_enabled

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled."""
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38)

    def _preprocess_observation(self, observation, *, train=True):
        """Helper method to preprocess observation."""
        observation = _preprocessing.preprocess_observation_pytorch(observation, train=train)
        return (
            list(observation.images.values()),
            list(observation.image_masks.values()),
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            observation.state,
        )

    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for PaliGemma transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []

        # Process images
        for img, img_mask in zip(images, img_masks, strict=True):

            def image_embed_func(img):
                return self.paligemma_with_expert.embed_image(img)

            img_emb = self._apply_checkpoint(image_embed_func, img)

            bsize, num_img_embs = img_emb.shape[:2]

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))

            # Create attention masks so that image tokens attend to each other
            att_masks += [0] * num_img_embs

        # Process language tokens
        def lang_embed_func(lang_tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # full attention between image and language inputs
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        # Get batch size from the first dimension of the concatenated tensors
        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks

    def embed_suffix(self, state, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        if not self.pi05:
            if self.state_proj.weight.dtype == torch.float32:
                state = state.to(torch.float32)

            # Embed state
            def state_proj_func(state):
                return self.state_proj(state)

            state_emb = self._apply_checkpoint(state_proj_func, state)

            embs.append(state_emb[:, None, :])
            bsize = state_emb.shape[0]
            device = state_emb.device

            state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
            pad_masks.append(state_mask)

            # Set attention masks so that image and language inputs do not attend to state or actions
            att_masks += [1]

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        # Fuse timestep + action information using an MLP
        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        if not self.pi05:
            time_emb = time_emb[:, None, :].expand_as(action_emb)
            action_time_emb = torch.cat([action_emb, time_emb], dim=2)

            # Apply MLP layers
            def mlp_func(action_time_emb):
                x = self.action_time_mlp_in(action_time_emb)
                x = F.silu(x)  # swish == silu
                return self.action_time_mlp_out(x)

            action_time_emb = self._apply_checkpoint(mlp_func, action_time_emb)
            adarms_cond = None
        else:
            # time MLP (for adaRMS)
            def time_mlp_func(time_emb):
                x = self.time_mlp_in(time_emb)
                x = F.silu(x)  # swish == silu
                x = self.time_mlp_out(x)
                return F.silu(x)

            time_emb = self._apply_checkpoint(time_mlp_func, time_emb)
            action_time_emb = action_emb
            adarms_cond = time_emb

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] + ([0] * (self.config.action_horizon - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks, adarms_cond

    def forward(self, observation, actions, noise=None, time=None) -> Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=True)

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)
        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        # Prepare attention masks
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        # Apply gradient checkpointing if enabled
        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
            (_, suffix_out, _), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return suffix_out

        suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )

        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)

        # Apply gradient checkpointing to final action projection if enabled
        def action_out_proj_func(suffix_out):
            return self.action_out_proj(suffix_out)

        v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)

        return F.mse_loss(u_t, v_t, reduction="none")

    @torch.no_grad()
    def sample_actions(
        self,
        device,
        observation,
        noise=None,
        num_steps=10,
        return_attention=GET_ATTN_MAP,
        episode_idx=0,
        save_attention_maps=GET_ATTN_MAP,
        accumulate_episode_attention=GET_ATTN_MAP,
        continue_episode=False,
        auto_finalize_episode=GET_ATTN_MAP,
    ) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = observation.state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)

        # Setup attention extraction if requested
        if save_attention_maps:
            if self.paligemma_with_expert.attention_extractor is None:
                self.paligemma_with_expert.setup_attention_extraction(
                    save_dir="attention_maps",
                )

            # Start episode-level attention accumulation if requested and this is a new episode
            if accumulate_episode_attention and not continue_episode:
                self.paligemma_with_expert.start_episode_attention_accumulation()

        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=False)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute image and language key value cache
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        dt = -1.0 / num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        step_idx = 0
        attn_sums = None
        attn_step_count = 0
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            if return_attention:
                v_t, step_attn = self.denoise_step(
                    state,
                    prefix_pad_masks,
                    past_key_values, 
                    x_t,
                    expanded_time,
                    return_attention=True,
                )
                # Accumulate attention maps for episode-level averaging
                if save_attention_maps and accumulate_episode_attention:
                    self.paligemma_with_expert.accumulate_step_attention(step_idx)
                # Also save individual step attention maps (optional)
                elif save_attention_maps:
                    self.paligemma_with_expert.save_attention_maps(
                        episode_idx=episode_idx,
                        step_idx=step_idx,
                        layer_name="denoising_step"
                    )
            else:
                v_t, step_attn_outputs = self.denoise_step(
                    state,
                    prefix_pad_masks,
                    past_key_values,
                    x_t,
                    expanded_time,
                    output_attentions=True,
                )
                attn_step_count += 1
                if attn_step_count == 3:
                    attn_sums = [att.detach().clone() for att in step_attn_outputs]
                

            # Euler step - use new tensor assignment instead of in-place operation
            x_t = x_t + dt * v_t
            time += dt
            step_idx += 1
        
        if not return_attention:
            attn_outputs = torch.stack(attn_sums, dim=0).div_(attn_step_count).detach() # [18, 1, 8, action_horizon, 968+action_horizon]
            
            attn_outputs = torch.mean(attn_outputs[..., -self.config.action_horizon:], dim=(0, 1, 2))
            # e_steps, info = pick_horizon_softpointer(attn_outputs)
            e_steps, info = bidir_soft_pointer(attn_outputs)
        else:
            e_steps = torch.tensor(10)

        # Save episode-level attention averages if accumulation was enabled
        if save_attention_maps and accumulate_episode_attention:
            self.paligemma_with_expert.save_episode_attention_averages(
                episode_idx,
                reset_after_save=auto_finalize_episode,
            )

        # Cleanup attention extraction hooks
        if save_attention_maps and auto_finalize_episode:
            self.paligemma_with_expert.clear_attention_extraction()

        return x_t, e_steps


    @torch.no_grad()
    def sample_multi_actions(
        self,
        device,
        observation,
        num_action_samples: int = 4,
        noises: list[Tensor] | Tensor | None = None,
        **sample_kwargs,
    ) -> tuple[Tensor, Tensor]:
        """
        Sample multiple action sequences per observation. For uncertainty-based proxy evaluation

        Args:
            device: Torch device.
            observation: Observation batch.
            num_action_samples: Number of action samples to draw per observation.
            noises: Optional collection of noise tensors aligned with samples
                (shape `[num_action_samples, b, action_horizon, action_dim]` or list of tensors).
            **sample_kwargs: Extra args forwarded to `sample_actions` (e.g., `num_steps`).

        Returns:
            actions: Tensor shaped `[b, num_action_samples, action_horizon, action_dim]`.
            e_steps: Tensor shaped `[num_action_samples, ...]` with per-sample horizons.
        """
        actions_list = []

        for idx in range(num_action_samples):
            noise_i = None
            if noises is not None:
                noise_i = noises[idx] if isinstance(noises, Tensor) else noises[idx]
            actions, e_steps = self.sample_actions(device, observation, noise=noise_i, **sample_kwargs)
            # Clone to avoid CUDAGraph output buffers being overwritten across samples
            actions_list.append(actions.detach().clone())

        actions = torch.stack(actions_list, dim=1)  # [b, num_action_samples, action_horizon, action_dim], b usually is 1
        return actions, torch.tensor(10)

    

    def finalize_episode_attention(self, episode_idx: int) -> None:
        """Persist averaged attention maps and release hooks for an episode."""
        if hasattr(self.paligemma_with_expert, "finalize_attention_episode"):
            self.paligemma_with_expert.finalize_attention_episode(episode_idx)


    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
        return_attention: bool = False,
        output_attentions: bool = False, 
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Prepare attention masks
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

        # If collecting attention for this step, enable and clear buffer
        if return_attention:
            self.paligemma_with_expert.collect_attention = True
            self.paligemma_with_expert.collected_attentions = []

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
            output_attentions=output_attentions,
        )

        # Retrieve attention maps if collected
        step_attn = None
        if return_attention:
            if len(self.paligemma_with_expert.collected_attentions) > 0:
                try:
                    step_attn = torch.stack(self.paligemma_with_expert.collected_attentions, dim=0)
                except Exception:
                    step_attn = list(self.paligemma_with_expert.collected_attentions)
            self.paligemma_with_expert.collect_attention = False

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        if return_attention:
            return v_t, step_attn
        return v_t, outputs_embeds[2]



@torch.no_grad()
def pick_horizon_softpointer(attn: torch.Tensor,
                             hold_thr: float = 0.3,
                             max_entropy_q: float = 0.9):
    """
    Estimate number of executed actions (N) from an attention map.
    Assumes a single forward soft pointer (no smoothing, run_len=1).

    Args:
        attn: [T, T] attention matrix (post-softmax preferred)
        hold_thr: threshold for detecting plateau in pointer (default=0.3)
        max_entropy_q: quantile cutoff for reliable low-entropy rows

    Returns:
        N: estimated executed actions (int tensor on same device)
        diags: diagnostics dictionary
    """
    assert attn.ndim == 2 and attn.size(0) == attn.size(1)
    T = attn.size(0)
    dev = attn.device
    eps = 1e-12

    # --- Row normalize ---
    A = attn / (attn.sum(-1, keepdim=True) + eps)

    # --- Soft pointer μ_i = E[j] per row ---
    idx = torch.arange(T, device=dev, dtype=A.dtype)
    mu = (A * idx).sum(-1)  # [T]

    # --- Enforce monotonic non-decreasing pointer ---
    mu = torch.maximum(mu, torch.cummax(mu, dim=0).values)

    # --- Entropy-based reliability mask ---
    ent = -(A.clamp_min(eps) * (A.clamp_min(eps)).log()).sum(-1) / math.log(T)
    thr_ent = torch.quantile(ent.float(), q=min(max_entropy_q, 0.999))
    reliable = ent <= thr_ent

    # --- Pointer increment Δμ ---
    prev = torch.cat([mu.new_tensor([0.0]), mu[:-1]])
    dmu = mu - prev
    dmu[0] = mu[0]

    # --- Detect first plateau (Δμ < hold_thr and reliable) ---
    is_hold = (dmu < hold_thr) & reliable
    stop_row = torch.nonzero(is_hold, as_tuple=False)
    stop_row = int(stop_row[0].item()) if len(stop_row) > 0 else T - 1

    # --- Executed actions N = floor(μ_stop) + 1 ---
    N = torch.clamp(torch.floor(mu[min(stop_row, T - 1)]) + 1, 1, T)

    # --- Diagnostics ---
    diags = dict(
        mu=mu,
        dmu=dmu,
        entropy=ent,
        entropy_thr=thr_ent,
        reliable=reliable,
        stop_row=stop_row,
        method="softpointer_simplified",
    )

    return N, diags
    

@torch.no_grad()
def _soft_pointer_prefix(A: torch.Tensor,
                         hold_thr: float = 0.3,
                         run_len: int = 1,
                         max_entropy_q: float = 0.9,):
    """
    One-way soft pointer that advances until a plateau (prefix horizon).
    Returns: mu [T], dmu [T], reliable mask [T], stop_row (int)
    """
    assert A.ndim == 2 and A.size(0) == A.size(1)
    dev, T = A.device, A.size(0)
    eps = 1e-12

    # Row-normalize just in case
    A = A / (A.sum(-1, keepdim=True) + eps)

    # Soft pointer mu_i = E[j]
    idx = torch.arange(T, device=dev, dtype=A.dtype)  # 0..T-1
    mu = (A * idx).sum(-1)  # [T]

    # Enforce monotone non-decreasing (no backward jumps)
    mu = torch.maximum(mu, torch.cummax(mu, dim=0).values)

    # Entropy mask (reliability)
    ent = -(A.clamp_min(eps) * (A.clamp_min(eps)).log()).sum(-1) / math.log(T)
    thr_ent = torch.quantile(ent.float(), q=min(max_entropy_q, 0.999))
    reliable = (ent <= thr_ent)

    # Progress Δμ, baseline at 0
    prev = torch.cat([mu.new_tensor([0.0]), mu[:-1]])
    dmu = mu - prev
    dmu[0] = mu[0] - 0.0

    # First run_len consecutive "holds" among reliable rows
    is_hold = (dmu < hold_thr) & reliable
    win = F.conv1d(is_hold.float()[None, None, :], torch.ones(1,1,run_len, device=dev)).squeeze()
    if win.numel() and (win >= run_len - 1e-6).any():
        stop_row = int(torch.nonzero(win >= run_len, as_tuple=False)[0].item())
    else:
        stop_row = T - 1

    return mu, dmu, reliable, stop_row


@torch.no_grad()
def bidir_soft_pointer(attn: torch.Tensor,
                       hold_thr: float = 0.3,
                       run_len: int = 1,
                       max_entropy_q: float = 0.9):
    """
    Forward + backward soft pointers. If they overlap, stitch them to cover all actions.
    Returns:
        j_hat: [T] estimated key index per row (float, 0-based)
        join_row: int where we stitch (or None if no overlap)
        diags: dict with forward/backward mu, horizons, etc.
    """
    assert attn.ndim == 2 and attn.size(0) == attn.size(1)
    dev, T = attn.device, attn.size(0)
    eps = 1e-12

    # Ensure row-normalized
    A = attn / (attn.sum(-1, keepdim=True) + eps)

    # ---- forward prefix pointer ----
    mu_f, dmu_f, rel_f, stop_f = _soft_pointer_prefix(
        A, hold_thr=hold_thr, run_len=run_len,
        max_entropy_q=max_entropy_q,
    )
    j_f = mu_f  # 0-based expected key index
    N_f = int(torch.clamp(torch.floor(mu_f[min(stop_f, T-1)]) + 1, 1, T).item())

    # ---- backward suffix pointer ----
    # Flip both axes, run the same logic, then map back.
    A_rev = torch.flip(A, dims=(0, 1))
    mu_b_rev, dmu_b_rev, rel_b_rev, stop_b_rev = _soft_pointer_prefix(
        A_rev, hold_thr=hold_thr, run_len=run_len,
        max_entropy_q=max_entropy_q,
    )
    # Map reversed μ back to original indexing:
    # row i in original corresponds to row T-1-i in reversed;
    # key index j in original corresponds to T-1 - j in reversed.
    mu_b = torch.flip(T - 1 - mu_b_rev, dims=(0,))  # [T]
    j_b = mu_b
    N_b = int(torch.clamp(torch.floor(mu_b[max(T-1-stop_b_rev, 0)]) + 1, 1, T).item())

    # ---- decide if forward & backward cover the whole range ----
    # We look for the earliest row where forward pointer "meets or passes" backward pointer.
    # Allow a 1-key tolerance to account for soft estimates.
    gap = j_b - j_f  # positive if backward is to the right of forward
    meet_mask = (gap <= 1.0)
    join_row = None
    if meet_mask.any():
        join_row = int(torch.nonzero(meet_mask, as_tuple=False)[0].item())

    diags = dict(
        mu_forward=mu_f, dmu_forward=dmu_f, reliable_forward=rel_f, stop_forward=stop_f, N_forward=N_f,
        mu_backward=mu_b, # already mapped back
        stop_backward=T-1-stop_b_rev, N_backward=N_b,
        join_row=join_row, gap=gap, method="bidir_soft_pointer"
    )
    N_f = diags["N_forward"]
    N_b = diags["N_backward"]

    if (N_f + N_b >= T) and (join_row is not None):
        N = T
    else:
        N = N_f
    return torch.tensor(N), diags
