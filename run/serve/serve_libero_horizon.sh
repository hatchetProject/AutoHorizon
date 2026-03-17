cd "$(dirname "$0")/../.."

export CUDA_VISIBLE_DEVICES=0

cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/

uv run scripts/serve_policy.py --port 8000 policy:checkpoint --policy.config=pi05_libero_h10 --policy.dir=checkpoints_torch/pi05_libero/