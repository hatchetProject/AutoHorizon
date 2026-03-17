import collections
import dataclasses
import logging
import math
import pathlib

import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model server parameters
    #################################################################################################################
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    elastic: bool = False
    random: bool = False
    action_trigger: bool = False
    uncertainty: bool = False
    action_curvature_threshold: float = 0.1
    dispersion_threshold: float = 0.1

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_spatial"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    )
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 25  # Number of rollouts per task

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = "data/libero/videos"  # Path to save videos

    seed: int = 7  # Random Seed (for reproducibility)


def eval_libero(args: Args) -> None:
    # Set random seed
    np.random.seed(args.seed)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")

    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    if args.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
    elif args.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
    elif args.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
    elif args.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
    elif args.task_suite_name == "libero_90":
        max_steps = 400  # longest training demo has 373 steps
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    # Start evaluation
    e_dict = {}
    total_episodes, total_successes = 0, 0
    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
        # Get task
        task = task_suite.get_task(task_id)

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)

        # Initialize LIBERO environment and task description
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

        # Start episodes
        task_episodes, task_successes = 0, 0
        
        execution_steps = []
        for episode_idx in tqdm.tqdm(range(args.num_trials_per_task)):


            # Reset environment
            env.reset()
            action_plan = collections.deque()
            episode_e_steps = []

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            # Setup
            t = 0
            replay_images = []

            while t < max_steps + args.num_steps_wait:
                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < args.num_steps_wait:
                        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    # Get preprocessed image
                    # IMPORTANT: rotate 180 degrees to match train preprocessing
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                    )
                    wrist_img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                    )

                    # Save preprocessed image for replay video
                    replay_images.append(img)

                    if not action_plan:
                        # Finished executing previous action chunk -- compute new chunk
                        # Prepare observations dict
                        multi_actions = 1 if args.uncertainty else 0
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/state": np.concatenate(
                                (
                                    obs["robot0_eef_pos"],
                                    _quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"],
                                )
                            ),
                            "prompt": str(task_description),
                            "episode": int(episode_idx),
                            "multi_actions": multi_actions,
                        }

                        # Query model to get action
                        if args.uncertainty:
                            server_outputs = client.infer(element)
                            action_chunk = server_outputs["actions"]
                        else:
                            server_outputs = client.infer(element)
                            action_chunk = server_outputs["actions"]
                            assert (
                                len(action_chunk) >= args.replan_steps
                            ), f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."

                        if args.elastic:
                            est_steps = server_outputs["e_steps"]
                            action_plan.extend(action_chunk[ :est_steps])
                            execution_steps.append(est_steps)
                        elif args.random:
                            num_steps = 1 + np.random.choice(np.arange(len(action_chunk)))
                            action_plan.extend(action_chunk[ :num_steps])
                        elif args.action_trigger:
                            action_array = np.asarray(action_chunk)
                            action_deltas = np.linalg.norm(np.diff(action_array, axis=0), axis=1)
                            trigger_idxs = np.flatnonzero(action_deltas > args.action_curvature_threshold)
                            horizon = max(1, trigger_idxs[0] + 1) if trigger_idxs.size else len(action_chunk)
                            action_plan.extend(action_chunk[:horizon])
                            execution_steps.append(horizon)
                        elif args.uncertainty:
                            actions_array = np.asarray(action_chunk)
                            # Remove leading singleton batch dimension if present
                            if actions_array.ndim == 4 and actions_array.shape[0] == 1:
                                actions_array = actions_array[0]

                            if actions_array.ndim == 3:
                                # [num_samples, horizon, action_dim]
                                mean_actions = actions_array.mean(axis=0)
                                per_step_std = actions_array.std(axis=0)
                            elif actions_array.ndim == 2:
                                mean_actions = actions_array
                                per_step_std = np.zeros_like(mean_actions)
                            else:
                                raise ValueError(f"Unexpected action_chunk shape: {actions_array.shape}")

                            dispersion = np.linalg.norm(per_step_std, axis=1)
                            trigger_idxs = np.flatnonzero(dispersion > args.dispersion_threshold)
                            horizon = max(1, int(trigger_idxs[0])) if trigger_idxs.size else mean_actions.shape[0]

                            action_plan.extend(mean_actions[:horizon])
                            execution_steps.append(horizon)
                        else:
                            action_plan.extend(action_chunk[: args.replan_steps])
                            execution_steps.append(args.replan_steps)

                        episode_e_steps.append(server_outputs["e_steps"])

                    action = action_plan.popleft()

                    obs, reward, done, info = env.step(action.tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1

                except Exception as e:
                    logging.error(f"Caught exception: {e}")
                    break
                
            task_episodes += 1
            total_episodes += 1

            # Save a replay video of the episode
            suffix = "success" if done else "failure"
            task_segment = task_description.replace(" ", "_")
            video_basename = f"task{task_id}_ep{episode_idx}_{task_segment}_{suffix}"
            imageio.mimwrite(
                pathlib.Path(args.video_out_path) / f"{video_basename}.mp4",
                [np.asarray(x) for x in replay_images],
                fps=10,
            )
            np.save(
                pathlib.Path(args.video_out_path) / f"{video_basename}_e_steps.npy",
                np.array(episode_e_steps),
            )

        e_dict[task_id] = execution_steps
    filename = f"e_step_files/{args.task_suite_name}_e_steps.npz"
    np.save(filename, e_dict)
    logging.info(f"{args.task_suite_name}, Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"Total episodes: {total_episodes}")


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
