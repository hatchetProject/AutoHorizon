cd "$(dirname "$0")/../.."

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export EGL_PLATFORM=surfaceless

# Fixed steps
for suite in libero_10 libero_spatial libero_object libero_goal; do
  for steps in 2 6 10; do
    for repeat in 1 2 3; do
      python examples/libero/main.py \
        --args.task-suite-name "$suite" \
        --args.replan_steps "$steps" \
        --args.video-out-path "data/base_h10/$suite" \
        --args.port 8000
    done
  done
done

# Random
for suite in libero_10 libero_spatial libero_object libero_goal; do
  for repeat in 1 2 3; do
    python examples/libero/main.py \
      --args.task-suite-name "$suite" \
      --args.video-out-path "data/random_h10/$suite" \
      --args.port 8000 --args.random
  done
done

# AutoHorizon
for suite in libero_10 libero_spatial libero_object libero_goal; do
  for repeat in 1 2 3; do
    python examples/libero/main.py \
      --args.task-suite-name "$suite" \
      --args.replan_steps 10 \
      --args.video-out-path "data/autohorizo_h10/$suite" \
      --args.port 8000 --args.elastic
  done
done