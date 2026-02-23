#!/bin/bash

python train_vq.py \
--exp-name MoSCo \
--batch-size 128 \
--vqvae-cfg default \
--total-iter 200000 \
--eval-iter 5000 \
--lr 2e-4 \
--dataname t2m \
--down-t 2 \
--depth 3 \
--seed 42 \
--quantizer ema_reset \
--dilation-growth-rate 3 \
--vq-act relu \
--commit 0.02 \
--loss-vel 0.1 \
--recons-loss l2
