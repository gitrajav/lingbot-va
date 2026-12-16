# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""Compact per-frame AdaLN modulation for TPU training.

Upstream repeats per-frame timesteps across every spatial patch before running
`condition_embedder` and stores `[1, L, 6, C]` across all 30 blocks, consuming
~50+ GiB at L=159,744. Because `condition_embedder` and AdaLN scale/shift/gate
are purely pointwise, running the embedder on `[1, 2*B*F]` frames and applying
broadcast modulation on reshaped `[1, N_f, S, C]` views is mathematically
identical while cutting AdaLN + embedder HBM from ~55 GiB to <0.2 GiB.

At ultra-long sequence lengths (L > 110,000, e.g. the 159,744 ceiling), inner
selective checkpointing of pure-ATen norm2 and chunked norm3+FFN eliminates
another ~13 GiB of per-block saved activations inside torch.compile(fullgraph=True)
so L=159,744 fits fully resident in 94.74 GiB/TC with zero host offload.
"""
import os

import torch
from torch.utils.checkpoint import checkpoint


def _tail_ckpt_min_len():
    return int(os.environ.get("LBVA_TPU_CKPT_TAIL_MIN_LEN", "110000"))


def _split_six(scale_shift_table, temb_f):
    t = scale_shift_table[None] + temb_f.float()
    return tuple(x.squeeze(2) for x in t.chunk(6, dim=2))


def modulate_norm(norm_x, scale_l, shift_l, scale_a, shift_a, scale_p, shift_p, s_lat, s_act, n_pad):
    """Apply (norm_x * (1 + scale) + shift) via per-frame broadcast without materializing [1, L, C] params."""
    n_lf = scale_l.shape[1]
    n_af = scale_a.shape[1]
    c = norm_x.shape[-1]
    n_lat = n_lf * s_lat
    n_act = n_af * s_act
    x_l = norm_x[:, :n_lat, :].view(1, n_lf, s_lat, c)
    y_l = (x_l * (1.0 + scale_l[:, :, None, :]) + shift_l[:, :, None, :]).reshape(1, n_lat, c)
    x_a = norm_x[:, n_lat:n_lat + n_act, :].view(1, n_af, s_act, c)
    y_a = (x_a * (1.0 + scale_a[:, :, None, :]) + shift_a[:, :, None, :]).reshape(1, n_act, c)
    if n_pad > 0:
        x_p = norm_x[:, n_lat + n_act:, :]
        y_p = x_p * (1.0 + scale_p) + shift_p
        return torch.cat([y_l, y_a, y_p], dim=1)
    return torch.cat([y_l, y_a], dim=1)


def gate_residual(x, y, gate_l, gate_a, gate_p, s_lat, s_act, n_pad):
    """Apply (x + y * gate) via per-frame broadcast without materializing [1, L, C] gate."""
    n_lf = gate_l.shape[1]
    n_af = gate_a.shape[1]
    c = x.shape[-1]
    n_lat = n_lf * s_lat
    n_act = n_af * s_act
    xl = x[:, :n_lat, :].view(1, n_lf, s_lat, c)
    yl = y[:, :n_lat, :].view(1, n_lf, s_lat, c)
    ol = (xl + yl * gate_l[:, :, None, :]).reshape(1, n_lat, c)
    xa = x[:, n_lat:n_lat + n_act, :].view(1, n_af, s_act, c)
    ya = y[:, n_lat:n_lat + n_act, :].view(1, n_af, s_act, c)
    oa = (xa + ya * gate_a[:, :, None, :]).reshape(1, n_act, c)
    if n_pad > 0:
        xp = x[:, n_lat + n_act:, :]
        yp = y[:, n_lat + n_act:, :]
        op = xp + yp * gate_p
        return torch.cat([ol, oa, op], dim=1)
    return torch.cat([ol, oa], dim=1)


def _run_self_attn(attn1, norm_hidden_states, rotary_emb, update_cache=0,
                   saved_splash=None, return_splash=False):
    if saved_splash is None and not return_splash:
        return attn1(norm_hidden_states, norm_hidden_states, norm_hidden_states,
                     rotary_emb, update_cache=update_cache, cache_name='pos')
    from .tpu_rope import apply_rotary_emb_real
    query = attn1.norm_q(attn1.to_q(norm_hidden_states)).unflatten(2, (attn1.heads, -1))
    key = attn1.norm_k(attn1.to_k(norm_hidden_states)).unflatten(2, (attn1.heads, -1))
    value = attn1.to_v(norm_hidden_states).unflatten(2, (attn1.heads, -1))
    if rotary_emb is not None:
        query = apply_rotary_emb_real(query, rotary_emb)
        key = apply_rotary_emb_real(key, rotary_emb)
    splash_o = splash_lse = None
    if return_splash:
        out, splash_o, splash_lse = attn1.attn_op.forward_save(query, key, value)
    else:
        out = attn1.attn_op.forward_reuse(query, key, value, saved_splash[0], saved_splash[1])
    out = out.flatten(2, 3).type_as(query)
    out = attn1.to_out[1](attn1.to_out[0](out))
    if return_splash:
        return out, splash_o, splash_lse
    return out


def transformer_block_forward(block, hidden_states, encoder_hidden_states, temb_cat,
                              rotary_emb, adaln_spec, update_cache=0,
                              saved_splash=None, return_splash=False):
    """Exact WanTransformerBlock.forward using compact per-frame AdaLN tensor [1, N_lf + N_af, 6, C]."""
    n_lf, s_lat, n_af, s_act, n_pad = adaln_spec
    temb_lat = temb_cat[:, :n_lf, :, :]
    temb_act = temb_cat[:, n_lf:n_lf + n_af, :, :]
    shift_l, scale_l, gate_l, c_shift_l, c_scale_l, c_gate_l = _split_six(block.scale_shift_table, temb_lat)
    shift_a, scale_a, gate_a, c_shift_a, c_scale_a, c_gate_a = _split_six(block.scale_shift_table, temb_act)
    p = block.scale_shift_table[None].float()
    shift_p, scale_p, gate_p, c_shift_p, c_scale_p, c_gate_p = tuple(x.squeeze(2) for x in p.chunk(6, dim=2))

    # 1. Self-attention
    norm_hidden_states = modulate_norm(
        block.norm1(hidden_states.float()),
        scale_l, shift_l, scale_a, shift_a, scale_p, shift_p,
        s_lat, s_act, n_pad,
    ).type_as(hidden_states)
    splash_o = splash_lse = None
    if return_splash:
        attn_output, splash_o, splash_lse = _run_self_attn(
            block.attn1, norm_hidden_states, rotary_emb, update_cache=update_cache, return_splash=True
        )
    else:
        attn_output = _run_self_attn(
            block.attn1, norm_hidden_states, rotary_emb, update_cache=update_cache, saved_splash=saved_splash
        )
    hidden_states = gate_residual(
        hidden_states.float(), attn_output.float(),
        gate_l, gate_a, gate_p, s_lat, s_act, n_pad,
    ).type_as(hidden_states)

    # 2. Cross-attention
    use_tail_ckpt = torch.is_grad_enabled() and hidden_states.shape[1] > _tail_ckpt_min_len()
    if use_tail_ckpt:
        norm_hidden_states = checkpoint(
            lambda h: block.norm2(h.float()).type_as(h), hidden_states, use_reentrant=False
        )
    else:
        norm_hidden_states = block.norm2(hidden_states.float()).type_as(hidden_states)
    attn_output = block.attn2(norm_hidden_states,
                              encoder_hidden_states,
                              encoder_hidden_states,
                              None,
                              update_cache=0,
                              cache_name='pos')
    hidden_states = hidden_states + attn_output

    # 3. Feed-forward
    if use_tail_ckpt:
        def _ffn_stage(h, csl, cshl, csa, csha, csp, cshp, cgl, cga, cgp):
            nh = modulate_norm(
                block.norm3(h.float()), csl, cshl, csa, csha, csp, cshp, s_lat, s_act, n_pad
            ).type_as(h)
            ff = torch.cat([checkpoint(block.ffn, c, use_reentrant=False) for c in nh.chunk(4, dim=1)], dim=1)
            return gate_residual(h.float(), ff.float(), cgl, cga, cgp, s_lat, s_act, n_pad).type_as(h)

        out = checkpoint(
            _ffn_stage, hidden_states, c_scale_l, c_shift_l, c_scale_a, c_shift_a,
            c_scale_p, c_shift_p, c_gate_l, c_gate_a, c_gate_p, use_reentrant=False,
        )
        return (out, splash_o, splash_lse) if return_splash else out

    norm_hidden_states = modulate_norm(
        block.norm3(hidden_states.float()),
        c_scale_l, c_shift_l, c_scale_a, c_shift_a, c_scale_p, c_shift_p,
        s_lat, s_act, n_pad,
    ).type_as(hidden_states)
    ff_output = block.ffn(norm_hidden_states)
    hidden_states = gate_residual(
        hidden_states.float(), ff_output.float(),
        c_gate_l, c_gate_a, c_gate_p, s_lat, s_act, n_pad,
    ).type_as(hidden_states)
    return (hidden_states, splash_o, splash_lse) if return_splash else hidden_states


def apply_final_norm_out(hidden_states, norm_out, scale_shift_table, latent_temb, action_temb,
                         s_lat, s_act, n_pad):
    """Exact final norm_out modulation from WanTransformer3DModel.forward_train."""
    tl = scale_shift_table[None] + latent_temb[:, :, None, :]
    shift_l, scale_l = tl[:, :, 0, :], tl[:, :, 1, :]
    ta = scale_shift_table[None] + action_temb[:, :, None, :]
    shift_a, scale_a = ta[:, :, 0, :], ta[:, :, 1, :]
    tp = scale_shift_table[None]
    shift_p, scale_p = tp[:, :, 0, :], tp[:, :, 1, :]
    return modulate_norm(
        norm_out(hidden_states.float()),
        scale_l, shift_l, scale_a, shift_a, scale_p, shift_p,
        s_lat, s_act, n_pad,
    ).type_as(hidden_states)
