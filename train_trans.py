import os
from os.path import join as pjoin
import json
import re
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from torch.distributions import Categorical

import clip

from options.get_eval_option import get_opt
import options.option_trans as option_trans
from options.option_trans import trans_bodypart_cfg

import utils.utils_model as utils_model
import utils.eval_bodypart as eval_bodypart
from utils.word_vectorizer import WordVectorizer
from utils.misc import EasyDict

import models.vqvae as vqvae_bodypart
from models.evaluator_wrapper import EvaluatorModelWrapper
import models.t2m_trans as trans_bodypart

from dataset import dataset_TM_train
from dataset import dataset_TM_eval
from dataset import dataset_tokenize


##### ---- Exp dirs ---- #####
args = option_trans.get_args_parser()
torch.manual_seed(args.seed)

# Load VQVAE and its configs
select_vqvae_ckpt = args.select_vqvae_ckpt
assert select_vqvae_ckpt in ['last', 'fid', 'div', 'top1', 'matching']
vqvae_train_dir = args.vqvae_train_dir
if select_vqvae_ckpt == 'last':
    args.vqvae_ckpt_path = os.path.join(vqvae_train_dir, 'net_' + select_vqvae_ckpt + '.pth')
else:
    args.vqvae_ckpt_path = os.path.join(vqvae_train_dir, 'net_best_' + select_vqvae_ckpt + '.pth')

print('\nLoading training argument...\n')
args.vqvae_training_options_path = os.path.join(vqvae_train_dir, 'train_config.json')
with open(args.vqvae_training_options_path, 'r') as f:
    vqvae_train_args_dict = json.load(f)
vqvae_train_args = EasyDict(vqvae_train_args_dict)
args.vqvae_train_args = vqvae_train_args

# Get running directory
prev_run_dirs = []
parent_dir = os.path.dirname(vqvae_train_dir)
if os.path.isdir(parent_dir):
    prev_run_dirs = [x for x in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, x))]
prev_run_ids = [re.match(r'^\d+', x) for x in prev_run_dirs]
prev_run_ids = [int(x.group()) for x in prev_run_ids if x is not None]
cur_run_id = max(prev_run_ids, default=-1) + 1

# Preprocess configuration
args.trans_arch_cfg = trans_bodypart_cfg[args.trans_cfg]
if args.no_fuse:
    args.use_fuse = False
else:
    args.use_fuse = True

if args.use_pkeep_scheduler:
    args.pkeep_scheduler = [0, 100000, 200000]
    args.pkeep_list = [0.5, 0.4, 0.3]
else:
    args.pkeep_scheduler = None

args.masktoken = True
desc = args.trans_cfg
args.run_dir = os.path.join(parent_dir, f'{cur_run_id:05d}-Trans-{args.exp_name}-{desc}')

assert not os.path.exists(args.run_dir)
print('Creating output directory...')
os.makedirs(args.run_dir)

# Quantized dataset directory
if not args.use_existing_vq_data:
    args.vq_dir = os.path.join(args.run_dir, f'quantized_dataset_{args.dataname}')
    assert not os.path.exists(args.vq_dir)
    print('Creating quantized dataset directory...')
    os.makedirs(args.vq_dir)
else:
    args.vq_dir = args.existing_vq_data_dir
    print('\n\n')
    print('####################################################')
    print('==> Warning: using existing tokenized motion data!  ')
    print('==> It is used for debug, do not use it in training!')
    print('####################################################')
    print('\n\n')


##### ---- Logger ---- #####
logger = utils_model.get_logger(args.run_dir)
writer = SummaryWriter(args.run_dir)
logger.info(json.dumps(vars(args), indent=4, sort_keys=True))

args.args_save_dir = os.path.join(args.run_dir, 'train_config.json')
args_dict = vars(args)
with open(args.args_save_dir, 'wt') as f:
    json.dump(args_dict, f, indent=4)


# [Bodypart VQVAE]: construction, weight loading
print('\n\n===> Constructing VQVAE for quantize...')
net = vqvae_bodypart.HumanVQVAEBodyPart(
    vqvae_train_args,
    vqvae_train_args['vqvae_arch_cfg']['parts_code_nb'],
    vqvae_train_args['vqvae_arch_cfg']['parts_code_dim'],
    vqvae_train_args['vqvae_arch_cfg']['parts_output_dim'],
    vqvae_train_args['vqvae_arch_cfg']['parts_hidden_dim'],
    vqvae_train_args['down_t'],
    vqvae_train_args['stride_t'],
    vqvae_train_args['depth'],
    vqvae_train_args['dilation_growth_rate'],
    vqvae_train_args['vq_act'],
    vqvae_train_args['vq_norm']
)
print('===> Loading VQVAE checkpoint from {}...'.format(args.vqvae_ckpt_path))
ckpt = torch.load(args.vqvae_ckpt_path, map_location='cpu')
net.load_state_dict(ckpt['net'], strict=True)
net.eval()
net.cuda()


##### ---- Prepare tokenized motion dataset ---- #####
print('\n\n===> Preparing the quantized motion for training:')

if not args.use_existing_vq_data:
    print('===> Constructing dataset for tokenize...')
    train_loader_token = dataset_tokenize.DATALoader(
        args.dataname, 1, unit_length=2**args.down_t)

    print('===> Getting the code...')
    for batch in train_loader_token:
        Root, R_Leg, L_Leg, Backbone, R_Arm, L_Arm, name = batch
        bs, seq = Root.shape[0], Root.shape[1]
        parts = [Root, R_Leg, L_Leg, Backbone, R_Arm, L_Arm]
        for i in range(len(parts)):
            parts[i] = parts[i].cuda().float()

        tokenized_parts = net.encode(parts)

        for i, part_name in enumerate(['Root', 'R_Leg', 'L_Leg', 'Backbone', 'R_Arm', 'L_Arm']):
            tok_p = tokenized_parts[i].cpu().numpy()
            np.save(pjoin(args.vq_dir, name[0] + '_' + part_name + '.npy'), tok_p)
else:
    print('\n\n')
    print('####################################################')
    print('==> Warning: using existing tokenized motion data!  ')
    print('==> It is used for debug, do not use it in training!')
    print('####################################################')
    print('\n\n')


##### ---- Dataloader ---- #####
print('\n\n===> Constructing dataset for evaluating transformer...')
w_vectorizer = WordVectorizer('./glove', 'our_vab')
val_loader = dataset_TM_eval.DATALoader(args.dataname, False, 32, w_vectorizer)

print('\n\n===> Constructing dataset for training transformer...')
train_loader = dataset_TM_train.DATALoader(
    dataset_name=args.dataname, vq_dir=args.vq_dir, unit_length=2**args.down_t,
    codebook_size=args.nb_code, batch_size=args.batch_size)
train_loader_iter = dataset_TM_train.cycle(train_loader)

# Prepare evaluation wrapper
print('\n\n===> Loading EvaluatorModelWrapper...')
dataset_opt_path = 'checkpoints/kit/Comp_v6_KLD005/opt.txt' if args.dataname == 'kit' else 'checkpoints/t2m/Comp_v6_KLD01/opt.txt'
wrapper_opt = get_opt(dataset_opt_path, torch.device('cuda'))
eval_wrapper = EvaluatorModelWrapper(wrapper_opt)


##### ---- Network ---- #####
print('\n\n===> Loading CLIP model...')
clip_model_path = '.cache/clip'
token_model, clip_preprocess = clip.load("ViT-B/32", device=torch.device('cuda'), jit=False, download_root=clip_model_path)
clip.model.convert_weights(token_model)
token_model.eval()
token_model = token_model.float()
for p in token_model.parameters():
    p.requires_grad = False

# [Transformer]: construction
print('\n\n===> Constructing transformer...')
trans_encoder = trans_bodypart.TransformerFuseHiddenDim(
    clip_dim=args.clip_dim,
    block_size=args.block_size,
    num_layers=args.num_layers,
    n_head=args.n_head_gpt,
    drop_out_rate=args.drop_out_rate,
    fc_rate=args.ff_rate,
    use_fuse=args.use_fuse,
    fuse_ver=args.fuse_ver,
    alpha=args.alpha,
    parts_code_nb=args.trans_arch_cfg['parts_code_nb'],
    parts_embed_dim=args.trans_arch_cfg['parts_embed_dim'],
    num_mlp_layers=args.trans_arch_cfg['num_mlp_layers'],
    fusev2_sub_mlp_out_features=args.trans_arch_cfg['fusev2_sub_mlp_out_features'],
    fusev2_sub_mlp_num_layers=args.trans_arch_cfg['fusev2_sub_mlp_num_layers'],
    fusev2_head_mlp_num_layers=args.trans_arch_cfg['fusev2_head_mlp_num_layers'],
    block_version=args.block_version,
    trans_dim=args.embed_dim_gpt,
    num_trans_blocks=args.num_trans_blocks
)

if args.resume_trans is not None:
    print('loading transformer checkpoint from {}'.format(args.resume_trans))
    ckpt = torch.load(args.resume_trans, map_location='cpu')
    trans_encoder.load_state_dict(ckpt['trans'], strict=True)

trans_encoder.train()
trans_encoder.cuda()

print(trans_encoder)
total_params = sum(p.numel() for p in trans_encoder.parameters())
trainable_params = sum(p.numel() for p in trans_encoder.parameters() if p.requires_grad)
print(f"Total parameters: {total_params/1e6:.2f}M")
print(f"Trainable parameters: {trainable_params/1e6:.2f}M")

##### ---- Optimizer & Scheduler ---- #####
optimizer = utils_model.initial_optim(args.decay_option, args.lr, args.weight_decay, trans_encoder, args.optimizer)
scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.lr_scheduler, gamma=args.gamma)

##### ---- Optimization goals ---- #####
loss_ce = torch.nn.CrossEntropyLoss()
loss_ce_batch = torch.nn.CrossEntropyLoss(ignore_index=train_loader.dataset.mot_pad_idx, reduction='none')

nb_iter = 0
nb_sample_train = 0
avg_loss_cls = {name: 0. for name in ['Root', 'R_Leg', 'L_Leg', 'Backbone', 'R_Arm', 'L_Arm']}
avg_acc_determine = {name: 0. for name in ['Root', 'R_Leg', 'L_Leg', 'Backbone', 'R_Arm', 'L_Arm']}
avg_acc_sample = {name: 0. for name in ['Root', 'R_Leg', 'L_Leg', 'Backbone', 'R_Arm', 'L_Arm']}
right_num_determine = {name: 0 for name in ['Root', 'R_Leg', 'L_Leg', 'Backbone', 'R_Arm', 'L_Arm']}
right_num_sample = {name: 0 for name in ['Root', 'R_Leg', 'L_Leg', 'Backbone', 'R_Arm', 'L_Arm']}

##### ---- Training ---- #####
use_kv = False if args.kv_cache is None else args.kv_cache
print('\n\n===> Pre-evaluation before training...')
best_fid, best_iter, best_div, best_top1, best_top2, best_top3, best_matching, writer, logger = \
    eval_bodypart.evaluation_transformer_batch(
        args.run_dir, val_loader, net, trans_encoder, logger, writer,
        0, best_fid=1000, best_iter=0, best_div=100,
        best_top1=0, best_top2=0, best_top3=0, best_matching=100, kv_cache=use_kv,
        clip_model=token_model, eval_wrapper=eval_wrapper, save=True)

print('\n\n===> Start training transformer...')
while nb_iter <= args.total_iter:

    if args.use_pkeep_scheduler:
        for i, step in enumerate(args.pkeep_scheduler):
            if step == nb_iter:
                args.pkeep = args.pkeep_list[i]

    batch = next(train_loader_iter)
    caption, Root, R_Leg, L_Leg, Backbone, R_Arm, L_Arm, token_len = batch

    gt_parts = [Root, R_Leg, L_Leg, Backbone, R_Arm, L_Arm]
    for i in range(len(gt_parts)):
        gt_parts[i] = gt_parts[i].cuda()
    m_tokens_len = token_len.cuda()
    bs = m_tokens_len.shape[0]

    text = clip.tokenize(caption, truncate=True).cuda()
    feat_text = token_model.encode_text(text).float()
    feat_text = feat_text.unsqueeze(1)

    input_parts = []
    mask_token_value = train_loader.dataset.mot_pad_idx + 1

    if args.sync_part_maskaug:
        input_p = gt_parts[0][:, :-1]
        if args.pkeep == -1:
            proba = np.random.rand(1)[0]
            mask = torch.bernoulli(proba * torch.ones(input_p.shape, device=input_p.device))
        else:
            mask = torch.bernoulli(args.pkeep * torch.ones(input_p.shape, device=input_p.device))
        mask = mask.round().to(dtype=torch.int64)

        for p in gt_parts:
            input_p = p[:, :-1]
            a_indices = mask * input_p + (1 - mask) * mask_token_value
            input_parts.append(a_indices)
    else:
        for p in gt_parts:
            input_p = p[:, :-1]
            if args.pkeep == -1:
                proba = np.random.rand(1)[0]
                mask = torch.bernoulli(proba * torch.ones(input_p.shape, device=input_p.device))
            else:
                mask = torch.bernoulli(args.pkeep * torch.ones(input_p.shape, device=input_p.device))
            mask = mask.round().to(dtype=torch.int64)
            a_indices = mask * input_p + (1 - mask) * mask_token_value
            input_parts.append(a_indices)

    parts_cls_pred = trans_encoder(input_parts, feat_text)
    for i in range(len(parts_cls_pred)):
        parts_cls_pred[i] = parts_cls_pred[i].contiguous()

    parts_loss_cls = {name: 0.0 for name in ['Root', 'R_Leg', 'L_Leg', 'Backbone', 'R_Arm', 'L_Arm']}

    for j, name in enumerate(['Root', 'R_Leg', 'L_Leg', 'Backbone', 'R_Arm', 'L_Arm']):
        batch_loss = loss_ce_batch(parts_cls_pred[j].permute(0, 2, 1), gt_parts[j])
        num = (batch_loss != 0).sum(dim=1)
        weight = gt_parts[j].shape[1] / num
        parts_loss_cls[name] = (batch_loss.mean(dim=1) * weight).mean()

        with torch.no_grad():
            _, cls_pred_index_determine = torch.max(parts_cls_pred[j], dim=2)
            probs = torch.softmax(parts_cls_pred[j], dim=2)
            dist = Categorical(probs)
            cls_pred_index_sample = dist.sample()
            right_num_determine[name] += (cls_pred_index_determine == gt_parts[j]).sum().item()
            right_num_sample[name] += (cls_pred_index_sample == gt_parts[j]).sum().item()

    loss_cls = 0.0
    for name in ['Root', 'R_Leg', 'L_Leg', 'Backbone', 'R_Arm', 'L_Arm']:
        loss_cls = loss_cls + parts_loss_cls[name]

    optimizer.zero_grad()
    loss_cls.backward()
    optimizer.step()
    scheduler.step()

    for name in ['Root', 'R_Leg', 'L_Leg', 'Backbone', 'R_Arm', 'L_Arm']:
        avg_loss_cls[name] = avg_loss_cls[name] + parts_loss_cls[name].item()

    nb_sample_train = nb_sample_train + (m_tokens_len + 1).sum().item()

    nb_iter += 1
    if nb_iter % args.print_iter == 0:
        msg = f"Train. Iter {nb_iter}:"
        for name in ['Root', 'R_Leg', 'L_Leg', 'Backbone', 'R_Arm', 'L_Arm']:
            avg_loss_cls[name] = avg_loss_cls[name] / args.print_iter
            avg_acc_determine[name] = right_num_determine[name] * 100 / nb_sample_train
            avg_acc_sample[name] = right_num_sample[name] * 100 / nb_sample_train
            writer.add_scalar('./Loss/train_' + name, avg_loss_cls[name], nb_iter)
            writer.add_scalar('./ACC_determine/train_' + name, avg_acc_determine[name], nb_iter)
            writer.add_scalar('./ACC_sample/train_' + name, avg_acc_sample[name], nb_iter)
            msg += f" [{name}] Loss. {avg_loss_cls[name]:.4f}, ACC_deter. {avg_acc_determine[name]:.3f}, ACC_sample. {avg_acc_sample[name]:.3f}"
            avg_loss_cls[name] = 0.
            right_num_determine[name] = 0
            right_num_sample[name] = 0

        logger.info(msg)
        nb_sample_train = 0

    if nb_iter % args.eval_iter == 0:
        best_fid, best_iter, best_div, best_top1, best_top2, best_top3, best_matching, writer, logger = \
            eval_bodypart.evaluation_transformer_batch(
                args.run_dir, val_loader, net, trans_encoder, logger, writer, nb_iter,
                best_fid, best_iter, best_div, best_top1, best_top2, best_top3, best_matching,
                kv_cache=use_kv, clip_model=token_model, eval_wrapper=eval_wrapper, save=True)

    if nb_iter == args.total_iter:
        msg_final = f"Train. Iter {best_iter} : FID. {best_fid:.5f}, Diversity. {best_div:.4f}, TOP1. {best_top1:.4f}, TOP2. {best_top2:.4f}, TOP3. {best_top3:.4f}"
        logger.info(msg_final)
        break
