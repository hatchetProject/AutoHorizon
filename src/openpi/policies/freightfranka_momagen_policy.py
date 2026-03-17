"""
Policy transforms for MoMaGen FreightFranka water2trash dataset.

This module defines how to transform data between the LeRobot dataset format
and the OpenPI model input/output format for the FreightFranka mobile manipulator.

FreightFranka uses 2 cameras:
1. Wrist camera (eef_link/Camera) -> left_wrist_0_rgb
2. Third-person camera (external) -> base_0_rgb
(right_wrist_0_rgb is unused, filled with zeros and masked out)

State: (16,) = arm_qpos(7) + gripper_qpos(2) + eef_pos(3) + eef_quat(4)
Action: (11,) = base(2) + arm_joints(7) + gripper(2)
"""

from dataclasses import dataclass
import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


@dataclass(frozen=True)
class FreightFrankaRepackTransform(transforms.DataTransformFn):
    """Repack LeRobot dataset keys, with third_person_image as optional."""

    def __call__(self, data: dict) -> dict:
        flat = transforms.flatten_dict(data)
        result = {
            "image": flat["image"],
            "state": flat["state"],
            "actions": flat["actions"],
            "prompt": flat.get("task", ""),
        }
        if "third_person_image" in flat:
            result["third_person_image"] = flat["third_person_image"]
        return result


def _parse_image(image) -> np.ndarray:
    """Parse image to uint8 (H, W, C) format.

    LeRobot stores images as float32 (C, H, W), but the model expects uint8 (H, W, C).
    """
    if image is None:
        return None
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
class FreightFrankaMomagenInputs(transforms.DataTransformFn):
    """
    Transform MoMaGen FreightFranka dataset to OpenPI model input format.

    Input (from LeRobot dataset):
        - image: RGB image from wrist/EEF camera
        - third_person_image: RGB image from third-person camera
        - state: (16,) float32 [arm_qpos(7) + gripper_qpos(2) + eef_pos(3) + eef_quat(4)]
        - actions: (11,) float32 [base(2) + arm_joints(7) + gripper(2)]
        - prompt: str (optional language instruction)

    Output (for OpenPI model):
        - image: dict with base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb (uint8 H,W,C)
        - image_mask: dict with validity masks
        - state: (16,) proprioception
        - actions: (11,) action vector
        - prompt: str

    Camera mapping (2 cameras):
        - base_0_rgb = third_person_image (external camera, main overview)
        - left_wrist_0_rgb = image (wrist/EEF camera)
        - right_wrist_0_rgb = zeros (unused, masked out)
    """
    model_type: _model.ModelType = _model.ModelType.PI0
    state_dim: int = 16
    action_dim: int = 11

    def __call__(self, data: dict) -> dict:
        # Parse wrist camera image (primary)
        wrist_image = _parse_image(data["image"])

        # Parse third-person camera image
        third_person_image = None
        if "third_person_image" in data and data["third_person_image"] is not None:
            third_person_image = _parse_image(data["third_person_image"])

        # Map to OpenPI's 3-camera slots (2 real cameras + 1 unused)
        # base_0_rgb = third-person (main overview)
        # left_wrist_0_rgb = wrist camera
        # right_wrist_0_rgb = unused (zeros)
        image_dict = {
            "base_0_rgb": third_person_image if third_person_image is not None else wrist_image,
            "left_wrist_0_rgb": wrist_image,
            "right_wrist_0_rgb": np.zeros_like(wrist_image),
        }

        has_third_person = third_person_image is not None

        image_mask = {
            "base_0_rgb": np.True_,
            "left_wrist_0_rgb": np.True_,
            # right_wrist is unused: PI0_FAST needs True for all slots, PI0 can mask it out
            "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
        }

        # Create inputs dict
        inputs = {
            "state": np.asarray(data["state"]).astype(np.float32),
            "image": image_dict,
            "image_mask": image_mask,
        }

        # Actions are only available during training
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"]).astype(np.float32)

        # Pass the prompt (language instruction) to the model
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclass(frozen=True)
class FreightFrankaMomagenOutputs(transforms.DataTransformFn):
    """
    Transform OpenPI model output back to FreightFranka action format.

    Used during inference to convert model predictions to robot commands.
    Output: (11,) = base(2) + arm_joints(7) + gripper(2)

    Gripper actions (dims 9-10) are binarized to 0.0 or 0.04 because
    the training data only contains these two values. Quantile normalization
    maps them to the extremes of [-1, 1], making it hard for the flow-matching
    model to predict exact values. Thresholding fixes this.
    """
    action_dim: int = 11
    gripper_threshold: float = 0.02  # midpoint between 0.0 and 0.04

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"][:, :self.action_dim])
        # Binarize gripper actions (dims 9-10): snap to 0.0 or 0.04
        gripper = actions[:, 9:11]
        gripper = np.where(gripper > self.gripper_threshold, 0.04, 0.0)
        actions[:, 9:11] = gripper
        return {"actions": actions}
