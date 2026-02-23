import math

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.distributions import Categorical

import models.pos_encoding as pos_encoding


class FuseModuleV2(nn.Module):
    """
    FuseModule with median trunk MLP.
    Reduces input dimension through a hidden layer before mapping to output dimension.
    """
    def __init__(self, in_features, out_features, num_mlp_layers=3, drop_out_rate=0.1, alpha=1.0, scale=2):
        super().__init__()
        assert num_mlp_layers >= 2

        module_list = []
        hidden_dim = (in_features + out_features) // scale
        module_list += [
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
        ]

        for i in range(num_mlp_layers - 1):
            in_dim = hidden_dim if i == 0 else out_features
            if i == num_mlp_layers - 1:
                module_list += [
                    nn.Linear(in_dim, out_features),
                    nn.Dropout(drop_out_rate)
                ]
            else:
                module_list += [
                    nn.Linear(in_dim, out_features),
                    nn.GELU()
                ]

        self.mlp = nn.Sequential(*module_list)
        self.alpha = alpha

    def forward(self, x):
        if isinstance(x, list):
            y = torch.cat(x, dim=-1)
        else:
            y = x
        out = self.mlp(y)
        return out


class TransformerFuseHiddenDim(nn.Module):

    def __init__(self,
                 clip_dim=512,
                 block_size=16,
                 num_layers=18,
                 num_trans_blocks=8,
                 n_head=8,
                 drop_out_rate=0.1,
                 fc_rate=4,

                 # FusionModule
                 use_fuse=True,
                 fuse_ver='V1_3',
                 alpha=1.0,
                 parts_code_nb={},
                 parts_embed_dim={},
                 num_mlp_layers=3,
                 fusev2_sub_mlp_out_features={},
                 fusev2_sub_mlp_num_layers=2,
                 fusev2_head_mlp_num_layers=2,
                 block_version='default',
                 trans_dim=512,
                 cond_len=1
                 ):
        super().__init__()

        self.parts_name = ['Root', 'R_Leg', 'L_Leg', 'Backbone', 'R_Arm', 'L_Arm']
        self.num_layers = num_layers

        self.use_fuse = use_fuse
        self.fuse_ver = fuse_ver
        self.alpha = alpha
        self.parts_code_nb = parts_code_nb
        self.parts_embed_dim = parts_embed_dim
        self.num_mlp_layers = num_mlp_layers
        self.fusev2_sub_mlp_out_features = fusev2_sub_mlp_out_features
        self.fusev2_sub_mlp_num_layers = fusev2_sub_mlp_num_layers
        self.fusev2_head_mlp_num_layers = fusev2_head_mlp_num_layers

        sum_parts_emb_dim = 0
        for name in self.parts_name:
            sum_parts_emb_dim += parts_embed_dim[name]

        for name in self.parts_name:
            num_vq = parts_code_nb[name]
            embed_dim = parts_embed_dim[name]

            tok_emb = nn.Embedding(num_vq + 3, embed_dim)  # 3: end token, pad token, mask token
            cond_emb = nn.Linear(clip_dim, embed_dim)
            pos_embed = pos_encoding.PositionEmbedding(block_size + cond_len - 1, embed_dim, 0.0, False)

            setattr(self, f'{name}_tok_emb', tok_emb)
            setattr(self, f'{name}_cond_emb', cond_emb)
            setattr(self, f'{name}_pos_embed', pos_embed)

            ln_f = nn.LayerNorm(embed_dim)
            head = nn.Linear(embed_dim, num_vq + 1, bias=False)
            setattr(self, f'{name}_ln_f', ln_f)
            setattr(self, f'{name}_head', head)

        self.block_version = block_version
        self.num_layers = num_layers
        self.num_trans_blocks = num_trans_blocks

        for i in range(self.num_layers):
            for j, name in enumerate(self.parts_name):
                ln = nn.LayerNorm(embed_dim)
                setattr(self, f'{name}_ln_{i}', ln)

            ln = nn.LayerNorm(sum_parts_emb_dim)
            setattr(self, f'ln_{i}', ln)

            for name in self.parts_name:
                out_mlp = FuseModuleV2(in_features=trans_dim, out_features=embed_dim,
                                        num_mlp_layers=num_mlp_layers, drop_out_rate=drop_out_rate, alpha=alpha)
                setattr(self, f'{name}_outmlp_{i}', out_mlp)

                ln = nn.LayerNorm(trans_dim)
                setattr(self, f'{name}_outln_{i}', ln)

            in_ln = nn.LayerNorm(sum_parts_emb_dim)
            setattr(self, f'inln_{i}', in_ln)
            in_mlp = FuseModuleV2(in_features=sum_parts_emb_dim, out_features=trans_dim,
                                        num_mlp_layers=num_mlp_layers, drop_out_rate=drop_out_rate, alpha=alpha)
            setattr(self, f'in_mlp_{i}', in_mlp)

        self.blocks = nn.Sequential(*[Block(trans_dim, block_size, n_head, drop_out_rate, fc_rate) for _ in range(num_trans_blocks)])

        self.part_embeddings = nn.Parameter(torch.randn(6, 1, 1, embed_dim))

        self.block_size = block_size
        self.apply(self._init_weights)

    def get_block_size(self):
        return self.block_size

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, parts_idxs, clip_feature):
        """
        :param parts_idxs:   List: [(B, 50), ..., (B, 50)]
        :param clip_feature:  Tensor: (B, 1, 512)
        :return: Each parts' predicted tokenized motion sequence logits.
        """
        B, T_text, _ = clip_feature.shape

        parts_token_embeddings = []
        for i, name in enumerate(self.parts_name):
            idx = parts_idxs[i]
            cond_emb = getattr(self, f'{name}_cond_emb')
            pos_embed = getattr(self, f'{name}_pos_embed')

            text_prefix_emb = cond_emb(clip_feature)
            if len(idx) == 0:
                token_embeddings = text_prefix_emb
            else:
                B2, t = idx.shape
                assert B2 == B
                tok_emb = getattr(self, f'{name}_tok_emb')
                motion_emb = tok_emb(idx)
                token_embeddings = torch.cat([text_prefix_emb, motion_emb], dim=1)

            x = pos_embed(x=token_embeddings) + self.part_embeddings[i]
            parts_token_embeddings.append(x)

        _, S, embed_dim = parts_token_embeddings[0].shape

        for i in range(self.num_layers):
            no_modified_input = []
            for j, name in enumerate(self.parts_name):
                ln = getattr(self, f'{name}_ln_{i}')
                no_modified_input.append(ln(parts_token_embeddings[j]))

            x_input = torch.cat(no_modified_input, dim=-1)

            in_mlp = getattr(self, f'in_mlp_{i}')
            in_ln = getattr(self, f'inln_{i}')
            x = in_mlp(in_ln(x_input))

            x = self.blocks(x)

            for j, name in enumerate(self.parts_name):
                out_fuse = getattr(self, f'{name}_outmlp_{i}')
                out_ln = getattr(self, f'{name}_outln_{i}')
                parts_token_embeddings[j] = parts_token_embeddings[j] + out_fuse(out_ln(x))

        parts_logits = []
        for i, name in enumerate(self.parts_name):
            x = parts_token_embeddings[i]
            ln_f = getattr(self, f'{name}_ln_f')
            head = getattr(self, f'{name}_head')
            x = ln_f(x)
            logits = head(x)
            parts_logits.append(logits[:, T_text-1:, :])

        return parts_logits

    def _transformer_step(self, x_step, caches):
        """
        Single-step update for fuse+transformer with KV-cache.
        x_step: list of P tensors, each (B,1,C_part)
        caches: list of length num_layers, each containing num_trans_blocks entries
        """
        out_step = x_step
        new_caches = [[] for _ in range(self.num_layers)]

        for i in range(self.num_layers):
            no_mod = []
            for j, name in enumerate(self.parts_name):
                ln = getattr(self, f'{name}_ln_{i}')
                no_mod.append(ln(out_step[j]))
            x_input = torch.cat(no_mod, dim=-1)

            in_mlp = getattr(self, f'in_mlp_{i}')
            in_ln = getattr(self, f'inln_{i}')
            x = in_mlp(in_ln(x_input))

            for blk_idx, block in enumerate(self.blocks):
                past_kv = caches[i][blk_idx]
                x, new_kv = block(x, past_key_value=past_kv, use_cache=True)
                new_caches[i].append(new_kv)

            for j, name in enumerate(self.parts_name):
                fuse = getattr(self, f'{name}_outmlp_{i}')
                ln2 = getattr(self, f'{name}_outln_{i}')
                out_step[j] = out_step[j] + fuse(ln2(x))

        return out_step, new_caches

    @torch.no_grad()
    def sample_with_cache(self, clip_feature, if_categorial=False, first_tokens=None):
        """
        Incremental decoding with KV-cache. Returns List of P tensors, each (B, L_out).
        """
        B, device = clip_feature.size(0), clip_feature.device
        max_len = self.block_size
        P = len(self.parts_name)

        x = []
        for p, name in enumerate(self.parts_name):
            cond_emb = getattr(self, f'{name}_cond_emb')
            pos_embed = getattr(self, f'{name}_pos_embed')
            part_emb = self.part_embeddings[p]
            text_pref = cond_emb(clip_feature)
            pos0 = torch.zeros((B, 1), dtype=torch.long, device=device)
            pe0 = pos_embed(positions=pos0)
            x.append(pe0 + text_pref + part_emb)

        caches = [[None] * self.num_trans_blocks for _ in range(self.num_layers)]

        outputs = [[] for _ in range(P)]
        for step in range(max_len):
            x, caches = self._transformer_step(x, caches)

            for p, name in enumerate(self.parts_name):
                ln_f = getattr(self, f'{name}_ln_f')
                head = getattr(self, f'{name}_head')
                logit = head(ln_f(x[p]))[:, -1, :]
                probs = F.softmax(logit, dim=-1)
                if if_categorial:
                    dist = Categorical(probs)
                    idx = dist.sample().unsqueeze(-1)
                else:
                    _, idx = torch.topk(probs, k=1, dim=-1)

                if step == 0:
                    if first_tokens is not None:
                        idx = first_tokens[p].to(device).unsqueeze(1)
                    outputs[p] = idx
                else:
                    outputs[p] = torch.cat((outputs[p], idx), dim=1)

                if step < max_len - 1:
                    pos_embed = getattr(self, f'{name}_pos_embed')
                    tok_emb = getattr(self, f'{name}_tok_emb')
                    part_emb = self.part_embeddings[p]
                    pos_i = torch.full((B, 1), step + 1, dtype=torch.long, device=device)
                    pe = pos_embed(positions=pos_i)
                    te = tok_emb(idx)
                    x[p] = pe + te + part_emb

        for i, name in enumerate(self.parts_name):
            outputs[i] = outputs[i][:, :-1]

        return outputs

    @torch.no_grad()
    def sample_with_cache_for_infer(self, clip_feature, if_categorial=False):
        """
        Incremental decoding with early stopping. Returns List of P tensors, each (B, L_out).
        """
        B, device = clip_feature.size(0), clip_feature.device
        max_len = self.block_size
        P = len(self.parts_name)
        stop_generate = False
        min_part_seq_len = 0

        x = []
        for p, name in enumerate(self.parts_name):
            cond_emb = getattr(self, f'{name}_cond_emb')
            pos_embed = getattr(self, f'{name}_pos_embed')
            part_emb = self.part_embeddings[p]
            text_pref = cond_emb(clip_feature)
            pos0 = torch.zeros((B, 1), dtype=torch.long, device=device)
            pe0 = pos_embed(positions=pos0)
            x.append(pe0 + text_pref + part_emb)

        caches = [[None] * self.num_trans_blocks for _ in range(self.num_layers)]

        outputs = [[] for _ in range(P)]
        for step in range(max_len):
            if stop_generate:
                break
            x, caches = self._transformer_step(x, caches)

            for p, name in enumerate(self.parts_name):
                ln_f = getattr(self, f'{name}_ln_f')
                head = getattr(self, f'{name}_head')
                logit = head(ln_f(x[p]))[:, -1, :]
                probs = F.softmax(logit, dim=-1)
                if if_categorial:
                    dist = Categorical(probs)
                    idx = dist.sample()
                    if idx == self.parts_code_nb[name]:
                        stop_generate = True
                        min_part_seq_len = outputs[p].shape[1]
                        break
                    idx = idx.unsqueeze(-1)
                else:
                    _, idx = torch.topk(probs, k=1, dim=-1)
                    if idx[0] == self.parts_code_nb[name]:
                        stop_generate = True
                        min_part_seq_len = outputs[p].shape[1]
                        break

                if step == 0:
                    outputs[p] = idx
                else:
                    outputs[p] = torch.cat((outputs[p], idx), dim=1)

                if step < max_len - 1:
                    pos_embed = getattr(self, f'{name}_pos_embed')
                    tok_emb = getattr(self, f'{name}_tok_emb')
                    part_emb = self.part_embeddings[p]
                    pos_i = torch.full((B, 1), step + 1, dtype=torch.long, device=device)
                    pe = pos_embed(positions=pos_i)
                    te = tok_emb(idx)
                    x[p] = pe + te + part_emb

        if min_part_seq_len == 0:
            outputs = [[] for _ in self.parts_name]
        else:
            for i, name in enumerate(self.parts_name):
                outputs[i] = outputs[i][:, :min_part_seq_len]

        return outputs

    @torch.no_grad()
    def sample(self, clip_feature, if_categorial=False):
        """
        Single-sample autoregressive generation (B=1).
        clip_feature: Tensor (1, 512).
        """
        assert len(clip_feature.shape) == 2
        assert clip_feature.shape[0] == 1
        clip_feature = clip_feature.unsqueeze(1)

        stop_generate = False
        min_part_seq_len = 0
        xs = [[] for _ in self.parts_name]

        for k in range(self.block_size):
            if stop_generate:
                break
            if k == 0:
                x = [[] for _ in self.parts_name]
            else:
                x = xs

            parts_logits = self.forward(x, clip_feature)

            for i, name in enumerate(self.parts_name):
                logits = parts_logits[i]
                out_seq_len = logits.shape[1]
                logits = logits[:, -1, :]
                probs = F.softmax(logits, dim=-1)

                if if_categorial:
                    dist = Categorical(probs)
                    idx = dist.sample()
                    if idx == self.parts_code_nb[name]:
                        stop_generate = True
                        min_part_seq_len = out_seq_len - 1
                        break
                    idx = idx.unsqueeze(-1)
                else:
                    _, idx = torch.topk(probs, k=1, dim=-1)
                    if idx[0] == self.parts_code_nb[name]:
                        stop_generate = True
                        min_part_seq_len = out_seq_len - 1
                        break

                if k == 0:
                    xs[i] = idx
                else:
                    xs[i] = torch.cat((xs[i], idx), dim=1)

            if k == self.block_size - 1:
                for i, name in enumerate(self.parts_name):
                    xs[i] = xs[i][:, :-1]
                return xs

        if min_part_seq_len == 0:
            xs = [[] for _ in self.parts_name]
        else:
            for i in range(len(xs)):
                xs[i] = xs[i][:, :min_part_seq_len]

        return xs

    def sample_merge(self, clip_feature, if_categorial=False, last=None):
        """
        Single-sample generation with optional continuation from last tokens.
        clip_feature: Tensor (1, 512).
        """
        assert len(clip_feature.shape) == 2
        assert clip_feature.shape[0] == 1

        stop_generate = False
        min_part_seq_len = 0

        if last is None:
            xs = [[] for _ in self.parts_name]
        else:
            xs = last
            min_part_seq_len = 1

        for k in range(self.block_size):
            if stop_generate:
                break
            if last is not None:
                k = k + 1
            if k == 0:
                x = [[] for _ in self.parts_name]
            else:
                x = xs

            parts_logits = self.forward(x, clip_feature)

            for i, name in enumerate(self.parts_name):
                logits = parts_logits[i]
                out_seq_len = logits.shape[1]
                logits = logits[:, -1, :]
                probs = F.softmax(logits, dim=-1)

                if if_categorial:
                    dist = Categorical(probs)
                    idx = dist.sample()
                    if idx == self.parts_code_nb[name]:
                        stop_generate = True
                        min_part_seq_len = out_seq_len - 1
                        break
                    idx = idx.unsqueeze(-1)
                else:
                    _, idx = torch.topk(probs, k=1, dim=-1)
                    if idx[0] == self.parts_code_nb[name]:
                        stop_generate = True
                        min_part_seq_len = out_seq_len - 1
                        break

                if k == 0:
                    xs[i] = idx
                else:
                    xs[i] = torch.cat((xs[i], idx), dim=1)

            if k == self.block_size - 1:
                for i, name in enumerate(self.parts_name):
                    xs[i] = xs[i][:, :-1]
                return xs

        if min_part_seq_len == 0:
            xs = [[] for _ in self.parts_name]
        else:
            for i in range(len(xs)):
                xs[i] = xs[i][:, :min_part_seq_len]

        return xs

    def sample_nostop(self, clip_feature, if_categorial=False):
        """
        Autoregressive generation without early stopping (for FLOPs evaluation).
        clip_feature: Tensor (1, 512).
        """
        assert len(clip_feature.shape) == 2
        assert clip_feature.shape[0] == 1
        clip_feature = clip_feature.unsqueeze(1)
        xs = [[] for _ in self.parts_name]

        for k in range(self.block_size):
            if k == 0:
                x = [[] for _ in self.parts_name]
            else:
                x = xs

            parts_logits = self.forward(x, clip_feature)

            for i, name in enumerate(self.parts_name):
                logits = parts_logits[i]
                logits = logits[:, -1, :]
                probs = F.softmax(logits, dim=-1)

                if if_categorial:
                    dist = Categorical(probs)
                    idx = dist.sample().unsqueeze(-1)
                else:
                    _, idx = torch.topk(probs, k=1, dim=-1)

                if k == 0:
                    xs[i] = idx
                else:
                    xs[i] = torch.cat((xs[i], idx), dim=1)

            if k == self.block_size - 1:
                for i, name in enumerate(self.parts_name):
                    xs[i] = xs[i][:, :-1]
                return xs

        return xs

    @torch.no_grad()
    def sample_batch_with_first_token(self, clip_feature, first_tokens, if_categorial=False):
        """
        Batch generation with given first tokens.
        clip_feature: Tensor (B, 512).
        first_tokens: List of tensors, each (B, 1).
        """
        B = clip_feature.size(0)
        xs = [[] for _ in self.parts_name]

        for i, name in enumerate(self.parts_name):
            xs[i] = first_tokens[i].to(clip_feature.device)

        for k in range(1, self.block_size):
            x = xs
            parts_logits = self.forward(x, clip_feature)

            for i, name in enumerate(self.parts_name):
                logits = parts_logits[i][:, -1, :]
                probs = F.softmax(logits, dim=-1)
                if if_categorial:
                    dist = Categorical(probs)
                    idx = dist.sample().unsqueeze(-1)
                else:
                    _, idx = torch.topk(probs, k=1, dim=-1)
                xs[i] = torch.cat((xs[i], idx), dim=1)

        for i, name in enumerate(self.parts_name):
            xs[i] = xs[i][:, :-1]

        return xs

    @torch.no_grad()
    def sample_batch(self, clip_feature, if_categorial=False):
        """
        Batch autoregressive generation for evaluation.
        clip_feature: Tensor (B, 1, 512).
        """
        xs = [[] for _ in self.parts_name]

        for k in range(self.block_size):
            if k == 0:
                x = [[] for _ in self.parts_name]
            else:
                x = xs

            parts_logits = self.forward(x, clip_feature)

            for i, name in enumerate(self.parts_name):
                logits = parts_logits[i][:, -1, :]
                probs = F.softmax(logits, dim=-1)
                if if_categorial:
                    dist = Categorical(probs)
                    idx = dist.sample().unsqueeze(-1)
                else:
                    _, idx = torch.topk(probs, k=1, dim=-1)

                if k == 0:
                    xs[i] = idx
                else:
                    xs[i] = torch.cat((xs[i], idx), dim=1)

        for i, name in enumerate(self.parts_name):
            xs[i] = xs[i][:, :-1]

        return xs


class CausalCrossConditionalSelfAttention(nn.Module):
    def __init__(self, embed_dim=512, block_size=16, n_head=8, drop_out_rate=0.1):
        super().__init__()
        assert embed_dim % n_head == 0
        self.n_head = n_head
        self.head_dim = embed_dim // n_head
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        self.attn_drop = nn.Dropout(drop_out_rate)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.resid_drop = nn.Dropout(drop_out_rate)

        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask.unsqueeze(0).unsqueeze(0))

    def forward(self, x, attn_mask=None, key_padding_mask=None,
                past_key_value=None, use_cache=False):
        B, T, C = x.size()
        nh, hs = self.n_head, self.head_dim

        q = self.q_proj(x).view(B, T, nh, hs).transpose(1, 2)
        k = self.k_proj(x).view(B, T, nh, hs).transpose(1, 2)
        v = self.v_proj(x).view(B, T, nh, hs).transpose(1, 2)

        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present_key_value = (k, v) if use_cache else None

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if attn_mask is None:
            full_mask = self.mask[0, 0, :T, :k.size(2)]
            if not use_cache:
                scores = scores.masked_fill(full_mask == 0, float("-inf"))
        else:
            scores = scores.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0) == 0, float("-inf"))

        if key_padding_mask is not None:
            kpm = key_padding_mask.view(B, 1, 1, -1)
            scores = scores.masked_fill(kpm, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        y = torch.matmul(attn, v)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_drop(self.proj(y))

        if use_cache:
            return y, present_key_value
        else:
            return y


class Block(nn.Module):
    def __init__(self, embed_dim=512, block_size=16, n_head=8, drop_out_rate=0.1, fc_rate=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.attn = CausalCrossConditionalSelfAttention(
            embed_dim, block_size, n_head, drop_out_rate
        )
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, fc_rate * embed_dim),
            nn.GELU(),
            nn.Linear(fc_rate * embed_dim, embed_dim),
            nn.Dropout(drop_out_rate),
        )

    def forward(self, x, attn_mask=None, key_padding_mask=None,
                past_key_value=None, use_cache=False):
        residual = x
        x_norm = self.ln1(x)
        if use_cache:
            attn_out, present_kv = self.attn(
                x_norm, attn_mask=attn_mask, key_padding_mask=key_padding_mask,
                past_key_value=past_key_value, use_cache=True)
        else:
            attn_out = self.attn(
                x_norm, attn_mask=attn_mask, key_padding_mask=key_padding_mask,
                past_key_value=None, use_cache=False)
            present_kv = None
        x = residual + attn_out

        y = self.ln2(x)
        ff = self.mlp(y)
        x = x + ff

        if use_cache:
            return x, present_kv
        else:
            return x
