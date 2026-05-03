cd /wly/Proj/Self-Forcing_plusplus

conda activate self_forcing

export MASTER_ADDR=127.0.0.1:29500

torchrun --nnodes=1 --nproc-per-node=8 --rdzv-id=5235 \
  --rdzv-backend=c10d \
  --rdzv-endpoint "$MASTER_ADDR" \
  train.py \
  --config_path configs/self_forcing_pp_dmd.yaml \
  --logdir logs/self_forcing_pp_dmd \
  --wandb-save-dir logs/self_forcing_pp_dmd 
