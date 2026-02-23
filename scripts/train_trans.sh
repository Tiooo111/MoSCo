#!/bin/bash

python train_trans.py \
--vqvae-train-dir output/00000-t2m-MoSCo/VQVAE-MoSCo-t2m-default \
--select-vqvae-ckpt last \
--exp-name MoSCo \
--pkeep 0.4 \
--batch-size 64 \
--trans-cfg default \
--fuse-ver V1_3 \
--alpha 1.0 \
--num-layers 1 \
--num-trans-blocks 8 \
--embed-dim-gpt 384 \
--nb-code 512 \
--n-head-gpt 12 \
--block-size 51 \
--ff-rate 4 \
--drop-out-rate 0.1 \
--total-iter 300000 \
--eval-iter 10000 \
--lr-scheduler 200000 \
--lr 0.0001 \
--dataname t2m \
--down-t 2 \
--kv-cache \
--depth 3 \
--seed 42 \
--quantizer ema_reset \
--dilation-growth-rate 3 \
--vq-act relu \
--block-version default
# --use-existing-vq-data \
# --existing-vq-data-dir output/00000-t2m-MoSCo/00000-Trans-MoSCo-default/quantized_dataset_t2m
# --resume-trans output/path/to/net_last.pth
