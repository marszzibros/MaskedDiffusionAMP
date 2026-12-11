"""Sample cyclic peptides from a trained checkpoint via topological cyclization at t = 0.5.

    python evaluation/sample_cyclic.py --checkpoint_path output/<run>/model-final.ckpt --num_samples 256
    python evaluation/sample_cyclic.py --checkpoint_path output/<run>/model-final.ckpt --num_samples 256 --mode direct

At t = 0.5, immediately after the one-shot SAFE grammar repair locks in a connected fragment graph:
  1. Locate the two backbone termini (degree-1 leaf fragments at maximum graph shortest-path distance,
     preferring backbone attachments at parenthesis depth 0 over Asn/Gln sidechain amide caps).
  2. Open an attachment point on each terminus (reusing the carbonyl linkage when a terminus is a 2-token
     `.N%k` amide cap, converting C-terminal `-C(=O)O` to `-C%k=O`, or attaching `%k` to the N-terminal amine)
     and locally re-mask terminal chemistry slots to avoid valence clashes with atoms unmasked in t in [0.3, 0.5).
  3. Close the macrocycle either by:
       - `linker` (default): appending a short `[MASK]`-filled bridge fragment (2-4 chemistry slots + 2 linkages)
         at the end of the SAFE sequence connecting both termini, or
       - `direct`: directly sharing a single linkage label between the two termini (head-to-tail cyclization).
  4. Continue reverse flow matching over t in [0.5, 1.0] so the DiT fills in compatible chemistry tokens.
"""
import argparse
from collections import Counter, deque
import csv
import json
import os
import random
import re
import sys

import numpy as np
from rdkit import Chem
import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from amp_diffusion import DiscreteFlowMatching, SafeDecoder  # noqa: E402
from training import variants                                # noqa: E402


def load_model(path, device, attn_backend):
    overrides = {"attn_backend": attn_backend} if attn_backend else {}
    model = DiscreteFlowMatching.load_from_checkpoint(path, map_location=device, **overrides)
    model.to(device)
    model.ema.move_shadow_params_to_device(device)
    return model.eval()


def saved_choice(checkpoint_path):
    """(tokenizer, order) that train.py recorded beside the checkpoint."""
    cfg = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "model_config.json")
    if not os.path.exists(cfg):
        raise SystemExit(f"{cfg} not found: pass --tokenizer and --order")
    with open(cfg) as fh:
        saved = json.load(fh)
    return saved["tokenizer"], saved.get("order", "dfs")


def _linkage_number(token_str):
    """Numeric label of a SAFE linkage token ('1' -> 1, '%12' -> 12, '%(100)' -> 100)."""
    s = str(token_str)
    if s.startswith("%(") and s.endswith(")"):
        return int(s[2:-1])
    if s.startswith("%"):
        return int(s[1:])
    return int(s)


def _split_fragments(tokens, dot_id):
    """Split a flat list of token IDs into fragments on `dot_id`."""
    frags, cur = [], []
    for tok in tokens:
        if tok == dot_id:
            frags.append(cur)
            cur = []
        else:
            cur.append(tok)
    frags.append(cur)
    return frags


def _join_fragments(frags, dot_id):
    out = []
    for idx, f in enumerate(frags):
        if idx > 0:
            out.append(dot_id)
        out.extend(f)
    return out


def _paren_depths(frag, open_id, close_id):
    """Parenthesis depth at every token index inside `frag`."""
    depths = []
    d = 0
    for t in frag:
        if t == open_id:
            depths.append(d)
            d += 1
        elif t == close_id:
            d = max(0, d - 1)
            depths.append(d)
        else:
            depths.append(d)
    return depths


def _remask_chemistry(frag, mask_id, topo_set, special_set):
    """Re-mask chemistry tokens inside a modified fragment while preserving all topology tokens."""
    return [
        t if (t in topo_set or t in special_set) else mask_id
        for t in frag
    ]


def _analyze_fragment_graph(frags, linkage_ids, open_id, close_id):
    """Extract inter-fragment edges, used linkage IDs, and intra-fragment ring digits."""
    used_links = set()
    inter_occ = {}   # link_id -> [(frag_idx, pos_in_frag, paren_depth), ...]
    intra_rings = [set() for _ in frags]

    for f_idx, frag in enumerate(frags):
        depths = _paren_depths(frag, open_id, close_id)
        counts = Counter(t for t in frag if t in linkage_ids)
        for t, cnt in counts.items():
            used_links.add(t)
            if cnt >= 2:
                intra_rings[f_idx].add(t)
            if cnt % 2 == 1:
                pos = max(idx for idx, tok in enumerate(frag) if tok == t)
                inter_occ.setdefault(t, []).append((f_idx, pos, depths[pos]))

    adj = [ [] for _ in frags ]
    edges = {}  # link_id -> ((f1, pos1, d1), (f2, pos2, d2))
    for link_id, occs in inter_occ.items():
        if len(occs) == 2 and occs[0][0] != occs[1][0]:
            (f1, p1, d1), (f2, p2, d2) = occs
            adj[f1].append((f2, link_id, p1, d1, p2, d2))
            adj[f2].append((f1, link_id, p2, d2, p1, d1))
            edges[link_id] = ((f1, p1, d1), (f2, p2, d2))

    return adj, edges, used_links, intra_rings


def _has_cycle(adj):
    """Return True if the undirected fragment graph `adj` already contains any cycle."""
    n = len(adj)
    visited = [False] * n
    for start in range(n):
        if visited[start]:
            continue
        stack = [(start, -1)]
        visited[start] = True
        while stack:
            u, parent = stack.pop()
            for nb, *_ in adj[u]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append((nb, u))
                elif nb != parent:
                    return True
    return False


def _is_sidechain_amide_cap(f_idx, frags, adj, mask_id, n_tok_id, open_id, close_id, linkage_ids, topo_set, special_set):
    """Detect 2-token `.N%k` sidechain caps on Asn/Gln (both internal and N-terminal).

    Internal Asn/Gln: `N1[C@@H](CC2=O)C3=O.N2` -> `%k` sits inside `(...)` (`nb_depth >= 1`).
    N-terminal Asn/Gln: `C1(=O)[C@@H](N)CC2=O.N2` -> `nb` starts with `C%L(=O)` and `%k` is at `nb_pos >= 5`.
    """
    frag = frags[f_idx]
    if len(frag) != 2 or len(adj[f_idx]) != 1:
        return False
    nb_idx, _, _, _, nb_pos, nb_depth = adj[f_idx][0]
    first_tok = frag[0]
    if n_tok_id is not None and first_tok not in (mask_id, n_tok_id):
        return False
    if len(adj[nb_idx]) < 2:
        return False
    # Internal Asn/Gln sidechain cap: `%k` is inside sidechain parentheses
    if nb_depth >= 1:
        return True
    # N-terminal Asn/Gln sidechain cap: `nb` starts with backbone carbonyl `C %L ( =O ) ...`
    nb_frag = frags[nb_idx]
    def is_chem(t):
        return t not in topo_set and t not in special_set
    if (
        len(nb_frag) >= 8
        and nb_pos >= 5
        and is_chem(nb_frag[0])
        and nb_frag[1] in linkage_ids
        and nb_frag[2] == open_id
        and is_chem(nb_frag[3])
        and nb_frag[4] == close_id
    ):
        return True
    return False


def _select_target_fragments(frags, adj, mask_id, n_tok_id, open_id, close_id, linkage_ids, topo_set, special_set):
    """Choose the two main-chain terminal fragments `(fA, fB)` at maximum graph distance."""
    n = len(frags)
    if n == 0:
        return None
    if n == 1:
        return (0, 0)

    sidechain_caps = {
        i for i in range(n)
        if _is_sidechain_amide_cap(i, frags, adj, mask_id, n_tok_id, open_id, close_id, linkage_ids, topo_set, special_set)
    }

    # Backbone leaves: non-cap fragments with degree 1 after ignoring sidechain amide caps.
    # This naturally surfaces an N-terminal Asn/Gln residue as a terminus instead of its `.N%k` sidechain cap.
    backbone_leaves = [
        i for i in range(n)
        if i not in sidechain_caps and sum(1 for nb, *_ in adj[i] if nb not in sidechain_caps) == 1
    ]
    leaves = [i for i in range(n) if len(adj[i]) == 1]

    if len(backbone_leaves) >= 2:
        candidates = backbone_leaves
    elif len(leaves) >= 2:
        candidates = leaves
    else:
        candidates = list(range(n))

    best_pair = None
    best_key = (-1, -1, -1)

    for src in candidates:
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            for v, *_ in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        for dst in candidates:
            if dst <= src or dst not in dist:
                continue
            # Prefer pairs where neither end is a sidechain cap, then longest graph distance,
            # then larger combined fragment token length
            not_side = int(src not in sidechain_caps) + int(dst not in sidechain_caps)
            key = (not_side, dist[dst], len(frags[src]) + len(frags[dst]))
            if key > best_key:
                best_key = key
                best_pair = (src, dst)

    return best_pair


def _open_terminus_attachment(
    f_idx,
    frags,
    adj,
    intra_rings,
    alloc_link_fn,
    mask_id,
    open_id,
    close_id,
    linkage_ids,
    topo_set,
    special_set,
    n_tok_id,
    allow_cap_drop=True,
):
    """Open an inter-fragment attachment on `frags[f_idx]`.

    Returns:
      (new_frag_or_None, link_id_or_None, polarity_or_None)
        - `(None, existing_link, 'C')` when a 2-token `.N%k` cap fragment is dropped so that `%k` on its
          neighbor carbonyl `...C%k=O` becomes directly available for cyclization.
        - `(None, None, None)` if no free linkage token is available.
        - `polarity` is `'C'` (carbonyl carbon `C%k=O`, prefers bonding to `N%k`) or
          `'N'` (amine/amide nitrogen `N%k`, prefers bonding to `C%k=O`).
    """
    frag = list(frags[f_idx])
    L = len(frag)
    f_intra_rings = intra_rings[f_idx]
    inter_links = {link_id for _, link_id, *_ in adj[f_idx]}

    def is_chem(t):
        return t not in topo_set and t not in special_set

    # Case 1: 2-token C-terminal amide cap `.N%k` (`[N/mask, %k]`) -> drop cap and reuse `%k` on `...C%k=O`
    if (
        allow_cap_drop
        and L == 2
        and is_chem(frag[0])
        and (n_tok_id is None or frag[0] in (mask_id, n_tok_id))
        and frag[1] in linkage_ids
        and len(adj[f_idx]) == 1
    ):
        _, existing_link, *_ = adj[f_idx][0]
        return None, existing_link, "C"

    new_link = alloc_link_fn(f_intra_rings)
    if new_link is None:
        return None, None, None
    depths = _paren_depths(frag, open_id, close_id)

    # Case 2A: Standard N-terminal residue starting with `C %L ( =O ) ...`
    # Checked BEFORE C-terminal `-C(=O)O` because N-terminal Val/Leu ends with isopropyl `-C(C)C`,
    # which shares the 5-token `[chem, '(', chem, ')', chem]` suffix with `-C(=O)O`.
    if L >= 6 and is_chem(frag[0]) and frag[1] in linkage_ids and frag[2] == open_id and is_chem(frag[3]) and frag[4] == close_id:
        # Look for top-level `( N )` branch right after `[C@@H]`/`[C@H]`, e.g. `C%10(=O)[C@H](N)CC(C)C`
        for j in range(5, L - 2):
            if depths[j] == 0 and frag[j] == open_id and is_chem(frag[j + 1]) and frag[j + 2] == close_id:
                rem_after = L - (j + 3)
                # When >= 2 tokens follow `( _ )` (Val/Leu/Ile/Arg/Phe/Tyr/Trp/His/Asn/Gln), `( _ )` is `(N)`.
                # When only 1 token follows (`L == 10`, e.g. Ala `(C)N`, Lys `(N)CCCCN`, Ser `(N)CO`, Cys `(N)CS`),
                # falling through to re-mask + append `%new` at the end yields `C%L(=O)[C@H](<sidechain>)N%new`,
                # which is the canonical internal topology for all four residues!
                if rem_after >= 2:
                    prefix = _remask_chemistry(frag[:j], mask_id, topo_set, special_set)
                    suffix = _remask_chemistry(frag[j + 3 :], mask_id, topo_set, special_set)
                    updated = prefix + [open_id, mask_id, new_link, close_id] + suffix
                    return updated, new_link, "N"
        # Glycine `C%L(=O)CN`, 1-token-sidechain `C%L(=O)[C@H](<sidechain>)N`,
        # or N-terminal Proline `C%L(=O)[C@@H]2CCCN2`: append `%new` at the end -> canonical internal topology
        if is_chem(frag[-1]) or frag[-1] in f_intra_rings:
            updated = _remask_chemistry(frag, mask_id, topo_set, special_set) + [new_link]
            return updated, new_link, "N"

    # Case 2B: Sidechain-first N-terminal residue, e.g. `CC[C@H](C)[C@H](N)C%L=O` or `C[C@H](N)C%L=O`
    # Require `frag[j + 4]` to be an inter-fragment linkage (not an intra-fragment ring digit like Proline's `2`)
    # and skip `j == 2` when the fragment starts with `C %L (=O)`.
    for j in range(L - 5):
        if j == 2 and frag[1] in linkage_ids:
            continue
        if (
            depths[j] == 0
            and frag[j] == open_id
            and is_chem(frag[j + 1])
            and frag[j + 2] == close_id
            and is_chem(frag[j + 3])
            and frag[j + 4] in inter_links
        ):
            prefix = _remask_chemistry(frag[:j], mask_id, topo_set, special_set)
            suffix = _remask_chemistry(frag[j + 3 :], mask_id, topo_set, special_set)
            updated = prefix + [open_id, mask_id, new_link, close_id] + suffix
            return updated, new_link, "N"

    # Case 3A: Parenthesized C-terminal carboxylic acid (e.g. Val/Ile/Thr `N%L[C@H](C(=O)O)C(C)C`).
    # Checked BEFORE trailing `-C(=O)O` because Val/Ile/Thr end in `-C(C)C` / `[C@@H](C)CC` / `[C@@H](C)O`,
    # which share the 5-token `[chem, '(', chem, ')', chem]` suffix with `-C(=O)O`.
    for j in range(L - 6):
        if (
            frag[j] == open_id
            and is_chem(frag[j + 1])
            and frag[j + 2] == open_id
            and is_chem(frag[j + 3])
            and frag[j + 4] == close_id
            and is_chem(frag[j + 5])
            and frag[j + 6] == close_id
        ):
            prefix = _remask_chemistry(frag[:j], mask_id, topo_set, special_set)
            suffix = _remask_chemistry(frag[j + 7 :], mask_id, topo_set, special_set)
            updated = prefix + [open_id, mask_id, new_link, mask_id, close_id] + suffix
            return updated, new_link, "C"

    # Case 3B: C-terminal carboxylic acid at end of fragment: `... C ( =O ) O`
    if (
        L >= 6
        and is_chem(frag[-5])
        and frag[-4] == open_id
        and is_chem(frag[-3])
        and frag[-2] == close_id
        and is_chem(frag[-1])
    ):
        updated = _remask_chemistry(frag[:-5], mask_id, topo_set, special_set) + [mask_id, new_link, mask_id]
        return updated, new_link, "C"

    # Case 4: Acyl / fatty-acid cap `[chem, %L, chem]` (e.g. `CCCCCCCCCCCCCCCC1=O` or `CC6=O`)
    if L == 3 and is_chem(frag[0]) and frag[1] in linkage_ids and is_chem(frag[2]):
        updated = [mask_id, new_link, mask_id, frag[1], mask_id]
        return updated, new_link, "N"

    # Fallback for unusual terminal fragments: avoid attaching after `=O` in `...C%L=O`
    remasked = _remask_chemistry(frag, mask_id, topo_set, special_set)
    if is_chem(frag[-1]) and not (L >= 2 and frag[-2] in linkage_ids):
        return remasked + [new_link], new_link, "N"
    return [mask_id, new_link] + remasked, new_link, "N"


def _build_linker_fragment(
    link_a,
    pol_a,
    link_b,
    pol_b,
    n_chem,
    mask_id,
    open_id,
    close_id,
    ring2_id,
):
    """Construct an in-distribution `[MASK]`-filled bridge fragment with `n_chem` chemistry slots (2..5).

    Matches the exact degree-2 SAFE residue/tether topologies from the `amide_brics` corpus:
      - 2 chem slots: `[MASK] %a [MASK] %b`                    (short alkyl/amine tether)
      - same polarity (C/C or N/N): symmetric `[MASK] %a [MASK] ... [MASK] %b` (`n_chem` slots)
      - 3 chem slots (C/N): `[MASK] %C [MASK] %N [MASK]`       (e.g. `N%cCC%n=O`, Glycine bridge)
      - 4 chem slots (C/N): `[MASK] %N ( [MASK] ) [MASK] 2 [MASK] 2 %C` (Proline turn bridge)
      - 5+ chem slots (C/N) or ring2 collision: `[MASK] %C [MASK] ( [MASK] ) [MASK] %N [MASK]` (chiral residue bridge)
    """
    # Orient so `link_c` is the C(=O) terminus (wants `N%c` on linker) and `link_n` is the N terminus (wants `C%n=O` on linker)
    if pol_a == "C" and pol_b == "N":
        link_c, link_n = link_a, link_b
    elif pol_b == "C" and pol_a == "N":
        link_c, link_n = link_b, link_a
    else:
        link_c, link_n = link_a, link_b

    if n_chem <= 2:
        return [mask_id, link_c, mask_id, link_n]

    if pol_a == pol_b:
        # Symmetric bridge when both termini have the same polarity (both carbonyls or both amines)
        return [mask_id, link_c] + [mask_id] * (n_chem - 1) + [link_n]

    if n_chem == 3:
        return [mask_id, link_c, mask_id, link_n, mask_id]

    if n_chem == 4 and ring2_id is not None and ring2_id not in (link_c, link_n):
        # Proline residue bridge: `C %n ( =O ) [C@@H] 2 CCCN 2 %c` (4 chemistry tokens, turn-inducing in cyclic peptides)
        return [mask_id, link_n, open_id, mask_id, close_id, mask_id, ring2_id, mask_id, ring2_id, link_c]

    # Chiral alpha-amino acid residue bridge: `N %c [C@@H] ( <sidechain> ) C %n =O`
    return [mask_id, link_c, mask_id, open_id, mask_id, close_id, mask_id, link_n, mask_id]


def cyclize_batch_at_half(
    seq_tensor,
    length_tensor,
    tokens_dict,
    mask_id,
    pad_id,
    max_length,
    mode="linker",
    min_linker_chem=2,
    max_linker_chem=4,
):
    """In-place topological cyclization right after `_check_and_mask_grammar` at t = 0.5."""
    open_id = tokens_dict.get("(")
    close_id = tokens_dict.get(")")
    dot_id = tokens_dict.get(".")
    n_tok_id = tokens_dict.get("N")
    ring2_id = tokens_dict.get("2")
    # Note: `[MASK]` is intentionally excluded from `special_set` because at t = 0.5 all topology tokens
    # are unmasked, so any `[MASK]` inside the SAFE body is an unrevealed chemistry token slot.
    special_set = {
        tokens_dict[k]
        for k in ("[PAD]", "[CLS]", "[SEP]", "[UNK]")
        if k in tokens_dict
    }

    linkage_pairs = []
    for tok_str, tok_id in tokens_dict.items():
        if re.fullmatch(r"([1-9]|%\d{2}|%\(\d+\))", str(tok_str)):
            linkage_pairs.append((_linkage_number(tok_str), tok_id))
    linkage_pairs.sort(key=lambda x: x[0])
    ordered_link_ids = [tid for _, tid in linkage_pairs]
    linkage_ids = set(ordered_link_ids)
    topo_set = linkage_ids | {t for t in (open_id, close_id, dot_id) if t is not None}

    B = seq_tensor.shape[0]
    device = seq_tensor.device
    seq_np = seq_tensor.detach().cpu().numpy().copy()
    len_np = length_tensor.detach().cpu().numpy().copy()

    for i in range(B):
        L_i = int(len_np[i])
        if L_i < 5 or dot_id is None:
            continue

        # Preserve `[CLS]` slot at index 0 and `[SEP]` slot at index L_i - 1
        cls_slot = int(seq_np[i, 0])
        sep_slot = int(seq_np[i, L_i - 1])
        body = [int(t) for t in seq_np[i, 1 : L_i - 1]]

        frags = _split_fragments(body, dot_id)
        frags = [f for f in frags if len(f) > 0]
        if len(frags) < 2:
            continue

        adj, edges, used_links, intra_rings = _analyze_fragment_graph(frags, linkage_ids, open_id, close_id)

        # If the model already sampled a large BRICS-sliced cyclic backbone fragment (>= 30 tokens with an internal ring)
        # or a cyclic inter-fragment graph, preserve its natural cycle untouched.
        if any(len(f) >= 30 and len(intra_rings[idx]) > 0 for idx, f in enumerate(frags)):
            continue
        if _has_cycle(adj):
            continue

        pair = _select_target_fragments(
            frags, adj, mask_id, n_tok_id, open_id, close_id, linkage_ids, topo_set, special_set
        )
        if pair is None or pair[0] == pair[1]:
            continue
        f_a, f_b = pair

        def alloc_link(forbidden=None):
            forb = forbidden or set()
            for cand in ordered_link_ids:
                if cand not in used_links and cand not in forb:
                    used_links.add(cand)
                    return cand
            return None

        # Open attachment on f_a first
        frag_a_new, link_a, pol_a = _open_terminus_attachment(
            f_a, frags, adj, intra_rings, alloc_link, mask_id, open_id, close_id,
            linkage_ids, topo_set, special_set, n_tok_id, allow_cap_drop=True,
        )
        if link_a is None:
            continue

        # Do not drop a second cap if `f_b` is `f_a`'s neighbor or shares the exact same neighbor as `f_a`
        allow_drop_b = True
        if frag_a_new is None and len(adj[f_a]) == 1:
            nb_a = adj[f_a][0][0]
            if nb_a == f_b or (len(adj[f_b]) == 1 and adj[f_b][0][0] == nb_a):
                allow_drop_b = False

        frag_b_new, link_b, pol_b = _open_terminus_attachment(
            f_b, frags, adj, intra_rings, alloc_link, mask_id, open_id, close_id,
            linkage_ids, topo_set, special_set, n_tok_id, allow_cap_drop=allow_drop_b,
        )
        if link_b is None:
            continue

        if mode == "direct":
            # Share a single linkage label directly between the two open termini
            target_a = f_a if frag_a_new is not None else adj[f_a][0][0]
            target_b = f_b if frag_b_new is not None else adj[f_b][0][0]
            if target_a == target_b:
                continue

            shared_link = link_a
            if shared_link in intra_rings[target_b]:
                shared_link = alloc_link(intra_rings[target_a] | intra_rings[target_b])
                if shared_link is None:
                    continue
                if frag_a_new is not None:
                    frag_a_new = [shared_link if t == link_a else t for t in frag_a_new]
                else:
                    frags[target_a] = [shared_link if t == link_a else t for t in frags[target_a]]

            if frag_b_new is not None:
                frag_b_new = [shared_link if t == link_b else t for t in frag_b_new]
            else:
                frags[target_b] = [shared_link if t == link_b else t for t in frags[target_b]]

            # If both ends have the same polarity, remask any unmodified cap-drop neighbor so chemistry can adapt
            if pol_a == pol_b:
                if frag_a_new is None:
                    frags[target_a] = _remask_chemistry(frags[target_a], mask_id, topo_set, special_set)
                if frag_b_new is None:
                    frags[target_b] = _remask_chemistry(frags[target_b], mask_id, topo_set, special_set)

            new_frags = []
            for idx, orig_f in enumerate(frags):
                if idx == f_a:
                    if frag_a_new is not None:
                        new_frags.append(frag_a_new)
                elif idx == f_b:
                    if frag_b_new is not None:
                        new_frags.append(frag_b_new)
                else:
                    new_frags.append(orig_f)
        else:
            # `linker` mode: append a short `[MASK]`-filled bridge fragment at the end connecting `link_a` and `link_b`
            n_chem = random.randint(min_linker_chem, max_linker_chem)
            linker_frag = _build_linker_fragment(
                link_a, pol_a, link_b, pol_b, n_chem,
                mask_id, open_id, close_id, ring2_id,
            )
            new_frags = []
            for idx, orig_f in enumerate(frags):
                if idx == f_a:
                    if frag_a_new is not None:
                        new_frags.append(frag_a_new)
                elif idx == f_b:
                    if frag_b_new is not None:
                        new_frags.append(frag_b_new)
                else:
                    new_frags.append(orig_f)
            new_frags.append(linker_frag)

        new_tokens = [cls_slot] + _join_fragments(new_frags, dot_id) + [sep_slot]
        if len(new_tokens) > max_length:
            # Skip modification if expanded sequence exceeds model max_length
            continue

        new_L = len(new_tokens)
        fill_id = pad_id if pad_id is not None else mask_id
        seq_tensor[i, :new_L] = torch.tensor(new_tokens, dtype=seq_tensor.dtype, device=device)
        if new_L < L_i:
            seq_tensor[i, new_L:L_i] = fill_id
        length_tensor[i] = new_L


def is_connected_macrocycle(smiles, min_ring_size=12):
    """Return `(is_connected_valid, has_macrocycle)` for a decoded SMILES string."""
    if not smiles:
        return False, False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, False
    conn = len(Chem.GetMolFrags(mol)) == 1
    if not conn:
        return False, False
    has_macro = any(len(ring) >= min_ring_size for ring in mol.GetRingInfo().AtomRings())
    return True, has_macro


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint_path", required=True)
    ap.add_argument("--num_samples", type=int, default=256)
    ap.add_argument("--output_file", default="results/samples_cyclic.csv")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--attn_backend", choices=("fa2", "sdpa", "auto"), default="auto",
                    help="override the checkpoint's attention kernel (default: auto)")
    ap.add_argument("--topo_eta", type=float, default=None, help="Langevin noise on topology tokens (default: the checkpoint's)")
    ap.add_argument("--chem_eta", type=float, default=None)
    ap.add_argument("--base_eta", type=float, default=None)
    ap.add_argument("--species", type=int, nargs="+", default=[0])
    ap.add_argument("--groups", type=int, nargs="+", default=[0])
    ap.add_argument("--mic", type=int, default=2, help="MIC bin; each sample uses this bin or a neighbour")
    ap.add_argument("--tokenizer", choices=variants.VARIANTS, default=None, help="default: from model_config.json")
    ap.add_argument("--order", choices=variants.ORDERS, default=None, help="default: from model_config.json")
    ap.add_argument("--mode", choices=("linker", "direct"), default="linker",
                    help="'linker': append a short [MASK] bridge fragment at t=0.5; 'direct': link termini directly")
    ap.add_argument("--min_linker_chem", type=int, default=3,
                    help="minimum chemistry [MASK] slots in appended linker fragment (2..4, default: 3)")
    ap.add_argument("--max_linker_chem", type=int, default=4,
                    help="maximum chemistry [MASK] slots in appended linker fragment (2..5, default: 4)")
    ap.add_argument("--min_macrocycle_size", type=int, default=12,
                    help="minimum atom count of a ring to report as a macrocycle (default: 12)")
    args = ap.parse_args()

    if args.min_linker_chem > args.max_linker_chem or args.min_linker_chem < 2:
        raise SystemExit("--min_linker_chem must be >= 2 and <= --max_linker_chem")

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint_path, device, args.attn_backend)
    for name in ("topo_eta", "chem_eta", "base_eta"):
        if getattr(args, name) is not None:
            setattr(model, name, getattr(args, name))
    model.hparams.num_steps = args.steps

    tokenizer, order = saved_choice(args.checkpoint_path) if args.tokenizer is None or args.order is None else (None, None)
    v = variants.resolve(args.tokenizer or tokenizer, args.order or order)
    decoder = SafeDecoder(v.vocab_path)
    if len(decoder.token_dict) != model.hparams.num_tokens:
        raise SystemExit(
            f"{v.name}/{v.order} has {len(decoder.token_dict)} tokens but the checkpoint was trained on "
            f"{model.hparams.num_tokens}: wrong --tokenizer or --order"
        )

    # Hook `_check_and_mask_grammar` so right after t=0.5 grammar repair finishes, we cyclize the repaired graph
    orig_check = model._check_and_mask_grammar

    def check_and_cyclize(seq_tensor, length_tensor, open_paren_id, close_paren_id, dot_token_id, linkage_token_ids):
        inv_mask, any_inv = orig_check(
            seq_tensor, length_tensor, open_paren_id, close_paren_id, dot_token_id, linkage_token_ids
        )
        if any_inv:
            seq_tensor.masked_fill_(inv_mask, model.mask_token_id)
        cyclize_batch_at_half(
            seq_tensor=seq_tensor,
            length_tensor=length_tensor,
            tokens_dict=decoder.token_dict,
            mask_id=model.mask_token_id,
            pad_id=model.pad_token_id,
            max_length=model.hparams.max_length,
            mode=args.mode,
            min_linker_chem=args.min_linker_chem,
            max_linker_chem=args.max_linker_chem,
        )
        empty_mask = torch.zeros_like(seq_tensor, dtype=torch.bool)
        return empty_mask, False

    model._check_and_mask_grammar = check_and_cyclize

    # Leave headroom below max_length when drawing lengths so the appended linker never overflows max_length
    headroom = max(16, args.max_linker_chem + 12)
    length_pool = np.minimum(decoder.length_pool(v.corpus_csv), model.hparams.max_length - headroom)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)

    n_decodable = 0
    n_connected = 0
    n_macrocycle = 0

    with open(args.output_file, "w", newline="") as f, torch.no_grad():
        out = csv.writer(f)
        out.writerow(["smiles", "safe"])
        for start in tqdm(range(0, args.num_samples, args.batch_size), desc=f"Sampling cyclic ({args.mode})"):
            n = min(args.batch_size, args.num_samples - start)
            mic = torch.zeros(n, model.dims["mic"], device=device)
            for b in range(n):
                mic[b, random.randint(max(0, args.mic - 1), min(model.dims["mic"] - 1, args.mic + 1))] = 1.0
            seqs = model.generate_sample(
                tokens_dict=decoder.token_dict,
                conditions={"species": args.species, "groups": args.groups, "mic": mic},
                scales={"species": 1.0, "groups": 1.0, "mic": 1.0},
                num_samples=n,
                max_length=model.hparams.max_length,
                length_pool=length_pool,
                decode_fn=decoder.decode,
                use_grammar_check=True,
            )
            for seq in seqs:
                smiles = decoder.smiles_from_safe(seq)
                n_decodable += smiles is not None
                conn, macro = is_connected_macrocycle(smiles, min_ring_size=args.min_macrocycle_size)
                n_connected += conn
                n_macrocycle += macro
                out.writerow([smiles or "INVALID", seq])

    total = args.num_samples
    print(
        f"{total} samples -> {args.output_file}\n"
        f"  decodable:   {n_decodable}/{total} ({n_decodable / total:.3f})\n"
        f"  validity:    {n_connected}/{total} ({n_connected / total:.3f})\n"
        f"  macrocyclic: {n_macrocycle}/{total} ({n_macrocycle / total:.3f}, ring >= {args.min_macrocycle_size} atoms)"
    )


if __name__ == "__main__":
    main()
