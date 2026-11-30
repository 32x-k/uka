#!/usr/bin/env python3
"""Compare the actual PyTorch student against a host parity fixture."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from dfly2_parity_check import load_safetensors, forward, RTOL
from dfly2_student_proto import DFly2ProtoConfig, DFly2StudentProto


def main(path):
    p = Path(path)
    m = json.loads((p / 'meta.json').read_text())
    w = load_safetensors(str(p / 'model.safetensors'))
    d = {name: np.load(p / (name + '.npy')) for name in
         ('input_ids', 'positions', 'anchor_hidden', 'taps')}
    for i in range(m['n_pairs']):
        for suffix in ('k', 'v', 'mask'):
            name = f'ctx{i}_{suffix}'
            d[name] = np.load(p / (name + '.npy'))
    cfg = DFly2ProtoConfig(hidden_size=m['hidden_size'], inter_size=m['inter_size'],
        num_layers=m['num_layers'], num_q_heads=m['num_q_heads'],
        num_kv_heads=m['num_kv_heads'], head_dim=m['head_dim'], rope_dim=m['rope_dim'],
        rope_theta=m['rope_theta'], rms_eps=m['rms_eps'], vocab_size=m['vocab_size'],
        mask_token_id=m['mask_token_id'], num_candidates=m['block_rows'] - 1,
        block_mode=m['block_mode'], use_tap_fc=m['use_tap_fc'],
        use_mtp_fusion=m['use_mtp_fusion'], use_hidden_correction=m['use_hidden_correction'])
    model = DFly2StudentProto(cfg).eval()
    mapping = {'embed.weight': 'token_embd.weight', 'final_norm.weight': 'norm.weight',
        'mtp_fusion.enorm.weight': 'mtp_fusion.e_norm.weight',
        'mtp_fusion.hnorm.weight': 'mtp_fusion.h_norm.weight',
        'correction.hidden_norm.weight': 'hidden_correction.h_norm.weight',
        'correction.embed_norm.weight': 'hidden_correction.e_norm.weight'}
    state = model.state_dict()
    for key in state:
        if key == 'mtp_fusion.gate':
            state[key].fill_(1)  # checkpoint contract folds away the training gate
            continue
        source = mapping.get(key, key)
        source = source.replace('.input_norm.', '.input_layernorm.')
        source = source.replace('.post_norm.', '.post_attention_layernorm.')
        source = source.replace('.attn.', '.self_attn.')
        if source.startswith('correction.'):
            source = 'hidden_' + source
        if key == 'lm_head.weight' and source not in w:
            source = 'output.weight' if 'output.weight' in w else 'token_embd.weight'
        state[key] = torch.from_numpy(w[source].copy())
    model.load_state_dict(state)
    t = lambda a: torch.from_numpy(a.copy())
    kv = [(t(d[f'ctx{i}_k'])[None], t(d[f'ctx{i}_v'])[None]) for i in range(m['n_pairs'])]
    masks = [t(d[f'ctx{i}_mask']).bool()[None] for i in range(m['n_pairs'])]
    with torch.no_grad():
        got = model.forward_batch(t(d['input_ids']).long()[None], t(d['positions'])[None],
            kv, masks, t(d['anchor_hidden'])[None], t(d['taps']).reshape(1, -1))[0][0].numpy()
    refs = {'host': np.load(p / 'logits.npy'), 'numpy': forward(w, m, d)}
    if (p / 'gpu_logits.npy').exists():
        refs['gpu'] = np.load(p / 'gpu_logits.npy')
    ok = True
    for name, ref in refs.items():
        if got.shape != ref.shape:
            print(f'proto vs {name}: shape mismatch {got.shape} != {ref.shape}')
            ok = False
            continue
        err = np.abs(got - ref)
        bad = int((err > RTOL * np.maximum(1, np.abs(ref))).sum())
        print(f'proto vs {name}: shape={got.shape} max_err={err.max():.6g} violations={bad}/{err.size}')
        ok &= got.shape == ref.shape and bad == 0
    print('PARITY:', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
