import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_agilex_example() -> dict:
    """Creates a random input example for the AgileX fold-shirt policy."""
    return {
        "observation/wrist_image_left": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image_right": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/pose_left": np.random.rand(6),
        "observation/pose_right": np.random.rand(6),
        "prompt": "fold the shirt",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class AgilexInputs(transforms.DataTransformFn):
    # Determines which model will be used.
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # Build a state vector from both poses and gripper signals.
        pose_l = np.asarray(data["observation/pose_left"]).reshape(-1)
        pose_r = np.asarray(data["observation/pose_right"]).reshape(-1)
        state = np.concatenate([pose_l, pose_r])

        base_image = _parse_image(data["observation/wrist_image_right"])
        aux_image = _parse_image(data["observation/wrist_image_left"])

        match self.model_type:
            case _model.ModelType.PI0 | _model.ModelType.PI05:
                names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                images = (base_image, aux_image, np.zeros_like(base_image))
                image_masks = (np.True_, np.True_, np.False_)
            case _model.ModelType.PI0_FAST:
                names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                images = (base_image, aux_image, np.zeros_like(base_image))
                image_masks = (np.True_, np.True_, np.True_)
            case _:
                raise ValueError(f"Unsupported model type: {self.model_type}")

        inputs = {
            "state": state,
            "image": dict(zip(names, images, strict=True)),
            "image_mask": dict(zip(names, image_masks, strict=True)),
        }

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        if "prompt" in data:
            prompt = data["prompt"]
        elif "task" in data:
            prompt = data["task"]
        else:
            prompt = "fold the shirt"
        if isinstance(prompt, bytes):
            prompt = prompt.decode("utf-8")
        inputs["prompt"] = prompt

        return inputs


@dataclasses.dataclass(frozen=True)
class AgilexOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        # The AgileX dataset uses 14-dim actions (pose deltas + gripper signals).
        # return {"actions": np.asarray(data["actions"][:, :14])}
        return {"actions": np.asarray(data["actions"][..., :14])}
