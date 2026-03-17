"""
Policy transforms for MoMaGen Franka pick-place-cup dataset.

This module defines how to transform data between the LeRobot dataset format
and the OpenPI model input/output format.
"""

from dataclasses import dataclass
import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def _parse_image(image) -> np.ndarray:
    """Parse image to uint8 (H, W, C) format.

    LeRobot stores images as float32 (C, H, W), but the model expects uint8 (H, W, C).
    """
    image = np.asarray(image)
    # Convert float to uint8
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    # Handle channel-first format (C, H, W) -> (H, W, C)
    if image.ndim == 3 and image.shape[0] in [1, 3, 4]:
        image = einops.rearrange(image, "c h w -> h w c")
    # Handle RGBA -> RGB
    if image.ndim == 3 and image.shape[-1] == 4:
        image = image[..., :3]
    return image


@dataclass(frozen=True)
class FrankaMomagenInputs(transforms.DataTransformFn):
    """
    Transform MoMaGen Franka dataset to OpenPI model input format.

    Input (from LeRobot dataset):
        - image: RGB image from EEF camera (may be float32 C,H,W or uint8 H,W,C)
        - state: (16,) float32 [arm_qpos(7) + gripper_qpos(2) + eef_pos(3) + eef_quat(4)]
        - actions: (9,) float32 [arm_joints(7) + gripper(2)]
        - prompt: str (optional language instruction)

    Output (for OpenPI model):
        - image: dict with base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb (uint8 H,W,C)
        - image_mask: dict with validity masks
        - state: (16,) proprioception
        - actions: (9,) action vector
        - prompt: str
    """
    model_type: _model.ModelType = _model.ModelType.PI0

    def __call__(self, data: dict) -> dict:
        # Parse image - convert to uint8 (H, W, C) format
        image = _parse_image(data["image"])

        # Create inputs dict
        inputs = {
            "state": np.asarray(data["state"]).astype(np.float32),
            "image": {
                # Use EEF camera as the primary "base" view
                "base_0_rgb": image,
                # Pad other camera slots with zeros (masked)
                "left_wrist_0_rgb": np.zeros_like(image),
                "right_wrist_0_rgb": np.zeros_like(image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        # Actions are only available during training
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"]).astype(np.float32)

        # Pass the prompt (language instruction) to the model
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclass(frozen=True)
class FrankaMomagenOutputs(transforms.DataTransformFn):
    """
    Transform OpenPI model output back to robot action format.

    Used during inference to convert model predictions to robot commands.
    """
    # Action dimension for Franka: 7 arm joints + 2 gripper
    action_dim: int = 9

    def __call__(self, data: dict) -> dict:
        # Only return the first action_dim actions since we pad to model action dimension
        # For Franka: 7 arm joints + 2 gripper = 9
        return {"actions": np.asarray(data["actions"][:, :self.action_dim])}


