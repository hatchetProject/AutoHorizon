"""
Utility functions for extracting and saving attention maps from transformer models.
"""
import os
import logging
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F
from pathlib import Path


class AttentionExtractor:
    """Extracts attention maps from transformer layers ending with "self_attn".
    
    Extracts both attn_output and attn_prob from modules that end with "self_attn".
    Supports episode-level accumulation and averaging of attention maps.
    """
    
    def __init__(self, 
                 target_suffixes: List[str] = None,
                 save_dir: str = "attention_maps",
                 collect_post_softmax: bool = True):
        """
        Initialize attention extractor.
        
        Args:
            target_suffixes: List of layer name suffixes to extract attention from (unused now)
            save_dir: Directory to save attention maps
        """
        self.target_suffixes = target_suffixes or ["self_attn.q_proj", "self_attn.k_proj"]  # Kept for compatibility
        self.save_dir = Path(save_dir)
        self.collect_post_softmax = collect_post_softmax  # Kept for compatibility
        self.collected_attention = {}

        # Episode-level accumulation keyed by layer -> step index -> list[Tensor]
        self.episode_attention_accumulator: Dict[str, Dict[int, List[torch.Tensor]]] = {}
        self.episode_step_count = 0
        
    def should_extract_attention(self, module_name: str) -> bool:
        """Check if attention should be extracted from this module.
        
        Only extracts attention from modules that end with "self_attn".
        """
        return module_name.endswith("self_attn")

    def should_track_projection(self, module_name: str) -> bool:
        """Check if projection module output shapes should be logged."""
        return any(module_name.endswith(suffix) for suffix in self.target_suffixes)
    
    def extract_attention_hook(self, module, input, output):
        """Hook function to extract attention weights during forward pass."""
        module_name = getattr(module, '_module_name', 'unknown')
        # logging.info(f"Hook called for module: {module_name}, output type: {type(output)}")
        
        # Handle tuple output (attn_output, attn_prob)
        if isinstance(output, tuple) and len(output) == 2:
            attn_output, attn_prob = output
            
            # Store both outputs separately
            # attn_output_key = f"{module_name}_attn_output"
            attn_prob_key = f"{module_name}_attn_prob"
            
            # if attn_output_key not in self.collected_attention:
            #     self.collected_attention[attn_output_key] = []
            if attn_prob_key not in self.collected_attention:
                self.collected_attention[attn_prob_key] = []
            
            # Detach and move to CPU to avoid memory issues
            # self.collected_attention[attn_output_key].append(attn_output.detach().cpu())
            self.collected_attention[attn_prob_key].append(attn_prob.detach().cpu())
            
            # logging.info(f"Collected attention for {module_name}: attn_output shape {attn_output.shape}, attn_prob shape {attn_prob.shape}")
        else:
            # Handle single output (fallback)
            if module_name not in self.collected_attention:
                self.collected_attention[module_name] = []
            self.collected_attention[module_name].append(output.detach().cpu())
            logging.info(f"Collected single output for {module_name}: shape {output.shape}")

    def projection_shape_hook(self, module, input, output):
        """Hook function to log output shapes for projection layers."""
        module_name = getattr(module, "_module_name", "unknown_projection")
        if isinstance(output, tuple):
            shapes = [tuple(o.shape) for o in output]
        else:
            shapes = [tuple(output.shape)]
        # logging.info("Projection %s output shape(s): %s", module_name, shapes)


    def save_attention_maps(self, 
                          episode_idx: int, 
                          step_idx: int,
                          layer_name: str = "combined") -> None:
        """
        Save collected attention maps to disk.
        
        Args:
            episode_idx: Episode index
            step_idx: Denoising step index  
            layer_name: Name for the saved file
        """
        if not self.collected_attention:
            logging.warning("No attention maps collected to save")
            return
            
        # Create directory structure: attention_maps/episode_X/step_Y/
        episode_dir = self.save_dir / f"episode_{episode_idx:06d}"
        step_dir = episode_dir / f"step_{step_idx:06d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # logging.info(f"Saving attention maps for episode {episode_idx}, step {step_idx}")
            # logging.info(f"Collected attention keys: {list(self.collected_attention.keys())}")
            
            # Save individual layer outputs (both attn_output and attn_prob)
            for layer_name_key, outputs in self.collected_attention.items():
                if outputs:
                    # Stack all outputs for this layer
                    stacked_outputs = torch.stack(outputs, dim=0)  # [num_steps, batch, seq, dim]
                    save_path = step_dir / f"{layer_name_key.replace('.', '_')}.pt"
                    torch.save(stacked_outputs, save_path)
                    # logging.info(f"Saved {layer_name_key} with shape {stacked_outputs.shape} to {save_path}")
                else:
                    logging.warning(f"No outputs found for {layer_name_key}")
                    
            # The attention probabilities are already computed and saved above
            # No need to recompute from Q and K since we're getting attn_prob directly
                        
        except Exception as e:
            logging.error(f"Failed to save attention maps for episode {episode_idx}, step {step_idx}: {e}")
        
        # Clear collected attention for next step
        self.clear_collected_attention()
    
    def clear_collected_attention(self):
        """Clear collected attention maps."""
        self.collected_attention.clear()

    def start_episode_accumulation(self):
        """Start accumulating attention maps for a new episode."""
        self.episode_attention_accumulator.clear()
        self.episode_step_count = 0
        logging.info("Started episode-level attention accumulation")
    
    @torch.compiler.disable
    def accumulate_episode_attention(self, step_idx: int):
        """Accumulate current step's attention maps into episode accumulator."""
        self.episode_step_count += 1

        for layer_name_key, outputs in self.collected_attention.items():
            if outputs:
                # Stack outputs for this step
                step_outputs = torch.stack(outputs, dim=0)  # [num_layers, batch, seq, dim]

                layer_accumulator = self.episode_attention_accumulator.setdefault(layer_name_key, {})
                step_accumulator = layer_accumulator.setdefault(step_idx, [])

                step_accumulator.append(step_outputs)

        # Clear current step's attention
        self.clear_collected_attention()

    def compute_episode_averages(self) -> Dict[str, Dict[int, torch.Tensor]]:
        """Compute average attention maps across all calls for each step in the episode.

        Returns:
            Nested dictionary mapping layer names to step indices and their averaged attention tensors.
        """
        episode_averages: Dict[str, Dict[int, torch.Tensor]] = {}

        for layer_name_key, step_outputs in self.episode_attention_accumulator.items():
            if not step_outputs:
                continue

            step_averages: Dict[int, torch.Tensor] = {}
            for step_idx, outputs_list in step_outputs.items():
                if not outputs_list:
                    continue

                # Stack all occurrences for this step: [num_calls, num_layers, batch, seq, dim]
                all_calls = torch.stack(outputs_list, dim=0)

                # Average across inference calls (dimension 0)
                episode_average = torch.mean(all_calls, dim=0)  # [num_layers, batch, seq, dim]

                step_averages[step_idx] = episode_average

                # logging.info(
                #     "Computed episode average for %s step %d: shape %s, aggregated over %d calls",
                #     layer_name_key,
                #     step_idx,
                #     episode_average.shape,
                #     len(outputs_list),
                # )

            if step_averages:
                episode_averages[layer_name_key] = step_averages

        return episode_averages

    @torch.compiler.disable
    def save_episode_averages(self, episode_idx: int, *, reset_after_save: bool = True) -> None:
        """Save averaged attention maps for the entire episode.

        Args:
            episode_idx: Episode index
            reset_after_save: Whether to clear accumulated attention after saving.
        """
        if not self.episode_attention_accumulator:
            logging.warning("No episode attention data to save")
            return

        # Compute averages
        episode_averages = self.compute_episode_averages()

        # Create directory structure: attention_maps/episode_X/
        episode_dir = self.save_dir / f"episode_{episode_idx:06d}"
        episode_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Save averaged attention maps grouped by step index
            for layer_name_key, step_averages in episode_averages.items():
                for step_idx, averaged_output in step_averages.items():
                    step_dir = episode_dir / f"step_{step_idx:06d}"
                    step_dir.mkdir(parents=True, exist_ok=True)

                    save_path = step_dir / f"{layer_name_key.replace('.', '_')}_episode_average.pt"
                    torch.save(averaged_output, save_path)
                    # logging.info(
                    #     "Saved episode average for %s step %d with shape %s to %s",
                    #     layer_name_key,
                    #     step_idx,
                    #     averaged_output.shape,
                    #     save_path,
                    # )

        except Exception as e:
            logging.error(f"Failed to save episode averages for episode {episode_idx}: {e}")

        if reset_after_save:
            # Clear episode accumulator
            self.episode_attention_accumulator.clear()
            self.episode_step_count = 0
    
    def register_hooks(self, model: torch.nn.Module) -> List[torch.utils.hooks.RemovableHandle]:
        """
        Register attention extraction hooks on the model.
        
        Args:
            model: PyTorch model to register hooks on
            
        Returns:
            List of hook handles for cleanup
        """
        hooks = []
        
        for name, module in model.named_modules():
            if self.should_extract_attention(name):
                # Set module name for identification
                module._module_name = name

                # Register hook
                hook = module.register_forward_hook(self.extract_attention_hook)
                hooks.append(hook)

            if self.should_track_projection(name):
                module._module_name = name
                hook = module.register_forward_hook(self.projection_shape_hook)
                hooks.append(hook)
        
        # logging.info(f"Total hooks registered: {len(hooks)}")
        return hooks
    
    def remove_hooks(self, hooks: List[torch.utils.hooks.RemovableHandle]):
        """Remove registered hooks."""
        for hook in hooks:
            hook.remove()
        logging.info("Removed all attention extraction hooks")
