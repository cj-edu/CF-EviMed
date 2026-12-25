# -*- coding: utf-8 -*-
"""Final CF-EviMed model: frozen factual medication predictor + shared directed evidence Gate.

The Gate receives only visit-level evidence-node states and produces one directed
shared evidence graph per admission. It receives no medication IDs, prototypes,
queries, labels, or medication-specific readouts. All medication predictions are
computed downstream by the unchanged Stage-1 decoder.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Dict, Optional

import torch
from torch import nn
import torch.nn.functional as F

TEXT_VIEWS = ("bg", "chronic", "acute", "exam", "med0", "safety")
DEFAULT_EVIDENCE_VIEWS = ("bg", "chronic", "acute", "exam", "med0", "safety", "d", "p")

class ViewProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        if int(in_dim) <= 0:
            raise ValueError(f"ViewProjector requires positive in_dim, got {in_dim}")
        self.net = nn.Sequential(
            nn.LayerNorm(int(in_dim)),
            nn.Linear(int(in_dim), int(out_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class MedicationLabelAwareDecoder(nn.Module):
    """User-specified Base decoder with a single linear output path.

    DrugBank semantic prototypes -> drug self-attention -> 4-head cross-attention
    over the full evidence memory -> residual addition -> Linear(d_model, 1).
    No post-aggregation LayerNorm, FFN, or split prior/evidence logits.
    """

    def __init__(
        self, *, proto_dim: int, d_model: int, nhead: int = 4,
        dropout: float = 0.1, ff_mult: int = 4,
    ) -> None:
        super().__init__()
        if int(d_model) % int(nhead) != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        dim_ff = int(d_model) * int(ff_mult)
        self.proto_proj = nn.Sequential(
            nn.LayerNorm(int(proto_dim)),
            nn.Linear(int(proto_dim), dim_ff),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(dim_ff, int(d_model)),
        )
        self.self_attn = nn.MultiheadAttention(
            int(d_model), int(nhead), dropout=float(dropout), batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            int(d_model), int(nhead), dropout=float(dropout), batch_first=True
        )
        self.medication_ln = nn.LayerNorm(int(d_model))
        self.drop = nn.Dropout(float(dropout))
        self.out = nn.Sequential(nn.Linear(int(d_model), 1))

    def forward(
        self,
        medication_prototypes: torch.Tensor,
        evidence_tokens: torch.Tensor,
        return_aux: bool = False,
        view_mask: Optional[torch.Tensor] = None,
    ):
        if evidence_tokens.ndim != 3:
            raise ValueError("evidence_tokens must be [B,N,D]")
        batch_size = int(evidence_tokens.size(0))
        if medication_prototypes.dim() == 2:
            medication_query = self.proto_proj(medication_prototypes).unsqueeze(0)
            medication_query = medication_query.expand(batch_size, -1, -1)
        elif medication_prototypes.dim() == 3:
            if int(medication_prototypes.size(0)) != batch_size:
                raise ValueError("Medication prototype batch dimension mismatch")
            medication_query = self.proto_proj(medication_prototypes)
        else:
            raise ValueError(
                "medication_prototypes must be [M,P] or [B,M,P], got "
                f"{tuple(medication_prototypes.shape)}"
            )

        self_context, _ = self.self_attn(
            medication_query, medication_query, medication_query, need_weights=False
        )
        medication_query = self.medication_ln(
            medication_query + self.drop(self_context)
        )

        key_padding_mask = None
        all_missing = None
        if view_mask is not None:
            if tuple(view_mask.shape) != tuple(evidence_tokens.shape[:2]):
                raise ValueError("Decoder view_mask must have shape [B,N]")
            view_mask = view_mask.to(device=evidence_tokens.device, dtype=torch.bool)
            evidence_tokens = evidence_tokens.masked_fill(~view_mask.unsqueeze(-1), 0.0)
            padding = ~view_mask
            if bool(padding.any()):
                key_padding_mask = padding.clone()
                all_missing = padding.all(dim=1)
                # Avoid softmax(all masked) NaNs, then discard all contribution.
                key_padding_mask[:, 0] &= ~all_missing

        evidence_context, attention = self.cross_attn(
            medication_query,
            evidence_tokens,
            evidence_tokens,
            key_padding_mask=key_padding_mask,
            need_weights=bool(return_aux),
            average_attn_weights=False,
        )
        if all_missing is not None:
            evidence_context = evidence_context.masked_fill(
                all_missing[:, None, None], 0.0
            )
        if attention is not None and view_mask is not None:
            attention = attention.masked_fill(~view_mask[:, None, None, :], 0.0)

        # ONE logits computation, exactly as requested. No separate logits.
        logits = self.out(medication_query + self.drop(evidence_context)).squeeze(-1)

        if return_aux:
            return logits, {
                "token_attn": attention,          # [B,H,M,N], not signed contributions
                "med_query": medication_query,    # [B,M,D]
                "evidence_context": evidence_context,  # [B,M,D] before final dropout
                "conditioned_med": None,
            }
        return logits

class SetAttentionBlock(nn.Module):
    """Set Transformer SAB: masked attention on an unordered collection of tokens."""

    def __init__(self, dim: int, nhead: int, dropout: float, ff_mult: int = 4) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.attn_ln = nn.LayerNorm(dim)
        self.ff_ln = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_mult), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
        )

    def forward(self, text: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        text = text.masked_fill(~mask.unsqueeze(-1), 0.0)
        # MHA needs at least one unmasked key. The temporary zero key is removed
        # again below; an all-missing text set must remain exactly zero.
        safe_mask = mask.clone()
        safe_mask[~mask.any(dim=1), 0] = True
        message, _ = self.attn(text, text, text, key_padding_mask=~safe_mask, need_weights=False)
        text = self.attn_ln(text + self.drop(message))
        text = text.masked_fill(~mask.unsqueeze(-1), 0.0)
        text = self.ff_ln(text + self.drop(self.ff(text)))
        return text.masked_fill(~mask.unsqueeze(-1), 0.0)

class Stage1MedicationPredictor(nn.Module):
    """Six source text tokens + individual codes -> Set Encoder -> Base linear decoder.

    Code and source masks are applied before and after *each* Set layer; padding
    never becomes a neighbor or decoder key. Set layers have no positional or
    source-index embeddings. Source-specific input projectors are retained from
    the earlier baseline, so source identity may still influence representations.
    """

    evidence_groups = DEFAULT_EVIDENCE_VIEWS

    def __init__(
        self, *, bg_dim: int, chronic_dim: int, acute_dim: int, exam_dim: int,
        med0_dim: int, safety_dim: int, d_dim: int, p_dim: int,
        num_med: int, med_prototypes: torch.Tensor,
        view_dim: int = 512, dropout: float = 0.1, nhead: int = 4,
        freeze_med_proto: bool = True, ff_mult: int = 4,
        use_view_mask: bool = True,
        set_layers: int = 2,
    ) -> None:
        super().__init__()
        if set_layers < 1:
            raise ValueError('set_layers must be >= 1 (strong baseline uses 2)')
        if med_prototypes.ndim != 2 or med_prototypes.shape[0] != int(num_med):
            raise ValueError('med_prototypes must be [num_med, proto_dim]')
        self.num_med = int(num_med)
        self.view_dim = int(view_dim)
        self.use_view_mask = bool(use_view_mask)
        proto = med_prototypes.detach().clone().float()
        if freeze_med_proto:
            self.register_buffer('med_prototypes', proto)
        else:
            self.med_prototypes = nn.Parameter(proto)

        for name, dim in zip(DEFAULT_EVIDENCE_VIEWS,
                             (bg_dim, chronic_dim, acute_dim, exam_dim,
                              med0_dim, safety_dim, d_dim, p_dim)):
            setattr(self, f'proj_{name}', ViewProjector(dim, view_dim, dropout))
        self.drop = nn.Dropout(dropout)
        self.token_ln = nn.LayerNorm(view_dim)
        self.set_encoder = nn.ModuleList([
            SetAttentionBlock(view_dim, nhead, dropout, ff_mult)
            for _ in range(int(set_layers))
        ])
        # Stage 1: use the user-provided Base decoder with a single Linear readout.
        self.decoder = MedicationLabelAwareDecoder(
            proto_dim=int(proto.shape[1]), d_model=view_dim,
            nhead=nhead, dropout=dropout, ff_mult=ff_mult,
        )

    def effective_masks(self, batch: Dict[str, torch.Tensor]):
        ref = batch['bg_embed']
        source_shape = (int(ref.shape[0]), len(DEFAULT_EVIDENCE_VIEWS))
        if self.use_view_mask:
            source = batch.get('view_mask')
            if source is None or tuple(source.shape) != source_shape:
                raise ValueError(f'view_mask must have shape {source_shape}')
            if source.dtype != torch.bool and not bool(((source == 0) | (source == 1)).all()):
                raise ValueError('view_mask must contain only 0 or 1')
            source = source.to(device=ref.device, dtype=torch.bool).clone()
        else:
            source = torch.ones(source_shape, dtype=torch.bool, device=ref.device)
        masks = []
        for i, role in enumerate(('d', 'p'), start=len(TEXT_VIEWS)):
            entities = batch[f'{role}_embed']
            code_mask = batch[f'{role}_mask']
            if entities.ndim != 3 or tuple(code_mask.shape) != tuple(entities.shape[:2]):
                raise ValueError(f'{role}_embed must be [B,N,D] with {role}_mask [B,N]')
            if entities.shape[0] != ref.shape[0]:
                raise ValueError(f'{role}_embed batch size mismatch')
            if code_mask.dtype != torch.bool and not bool(((code_mask == 0) | (code_mask == 1)).all()):
                raise ValueError(f'{role}_mask must contain only 0/1')
            masks.append(code_mask.to(device=ref.device, dtype=torch.bool) & source[:, i:i+1])
        return source[:, :len(TEXT_VIEWS)], masks[0], masks[1]

    def encode_evidence(
        self, batch: Dict[str, torch.Tensor],
        evidence_keep_mask: Optional[torch.Tensor] = None,
    ):
        text_mask, d_mask, p_mask = self.effective_masks(batch)
        text = torch.stack([
            getattr(self, f'proj_{v}')(self.drop(batch[f'{v}_embed']))
            for v in TEXT_VIEWS
        ], dim=1)
        d = self.proj_d(self.drop(batch['d_embed']))
        p = self.proj_p(self.drop(batch['p_embed']))
        original_tokens = torch.cat([text, d, p], dim=1)
        memory_mask = torch.cat([text_mask, d_mask, p_mask], dim=1)
        # Counterfactual deletion takes effect BEFORE any Set attention.
        if evidence_keep_mask is not None:
            if tuple(evidence_keep_mask.shape) != tuple(memory_mask.shape):
                raise ValueError("evidence_keep_mask must be [B, 6 + Nd + Np]")
            memory_mask = memory_mask & evidence_keep_mask.to(
                device=memory_mask.device, dtype=torch.bool,
            )
        text_mask = memory_mask[:, :len(TEXT_VIEWS)]
        d_mask = memory_mask[:, len(TEXT_VIEWS):len(TEXT_VIEWS)+d.shape[1]]
        p_mask = memory_mask[:, len(TEXT_VIEWS)+d.shape[1]:]
        tokens = self.token_ln(original_tokens)
        tokens = tokens.masked_fill(~memory_mask.unsqueeze(-1), 0.0)
        for block in self.set_encoder:
            tokens = block(tokens, memory_mask)
        # All valid tokens, in original order, reach Base decoder.
        num_d = d_mask.shape[1]
        return tokens, memory_mask, {
            'text_tokens': tokens[:, :len(TEXT_VIEWS)],
            'entity_tokens': tokens[:, len(TEXT_VIEWS):],
            'text_mask': text_mask,
            'entity_mask': torch.cat([d_mask, p_mask], dim=1),
            'd_mask': d_mask, 'p_mask': p_mask,
            'memory_slices': {
                'text': (0, len(TEXT_VIEWS)),
                'd': (len(TEXT_VIEWS), len(TEXT_VIEWS) + num_d),
                'p': (len(TEXT_VIEWS) + num_d, tokens.shape[1]),
            },
            'token_order': 'bg,chronic,acute,exam,med0,safety,individual_d_codes,individual_p_codes',
        }

    def forward(
        self, batch: Dict[str, torch.Tensor], return_aux: bool = False,
        evidence_keep_mask: Optional[torch.Tensor] = None,
    ):
        tokens, memory_mask, aux = self.encode_evidence(batch, evidence_keep_mask)
        if return_aux:
            logits, dec_aux = self.decoder(
                self.med_prototypes, tokens, return_aux=True, view_mask=memory_mask
            )
            return logits, {'tokens': tokens, 'view_mask': memory_mask, **aux, **dec_aux}
        return self.decoder(self.med_prototypes, tokens, view_mask=memory_mask)

@contextmanager
def math_sdpa_for_gate():
    """Force the math SDPA backend for differentiable medication cross-attention.

    The evidence Set-attention blocks now use explicit Q/K/V projections and
    multiplicative gate renormalization in ``block_with_edges``. This context
    remains for the medication decoder's chunked cross-attention call, keeping
    its backward path on the stable math backend, including checkpoint replay.
    """
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            yield
    except ImportError:
        # Legacy PyTorch 2.x interface.
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_mem_efficient=False, enable_math=True
        ):
            yield

def inputs_and_mask(model, batch):
    """Exact input projection path of Stage1MedicationPredictor.encode_evidence."""
    text_mask, d_mask, p_mask = model.effective_masks(batch)
    text = torch.stack([getattr(model, f'proj_{v}')(model.drop(batch[f'{v}_embed']))
                        for v in TEXT_VIEWS], dim=1)
    d = model.proj_d(model.drop(batch['d_embed']))
    p = model.proj_p(model.drop(batch['p_embed']))
    mask = torch.cat((text_mask, d_mask, p_mask), dim=1)
    tokens = model.token_ln(torch.cat((text,d,p),dim=1))
    tokens = tokens.masked_fill(~mask.unsqueeze(-1),0.0)
    return tokens,mask

def valid_edges(mask):
    """[B,N,N] valid directed off-diagonal pairs (row target, column source)."""
    n = mask.shape[1]
    eye = torch.eye(n,device=mask.device,dtype=torch.bool)
    return mask[:,:,None] & mask[:,None,:] & ~eye[None]

def block_with_edges(block, x, mask, g):
    """Set-attention block with hard-forward / soft-backward edge gates.

    Args:
        block: SetAttentionBlock whose ``attn`` is batch-first self-attention.
        x:     [B, N, D] token states.
        mask:  [B, N] valid-token mask (True means valid).
        g:     [B, N, N] directed edge gates (row target, column source). In STE training, forward values are 0/1
               while gradients follow the continuous Hard-Concrete surrogate.

    The gated attention is computed directly from unnormalized positive weights:

        W = exp(QK^T / sqrt(d) - row_max)
        A_g = (W * g) / sum_j(W * g)

    This is algebraically equivalent to first computing softmax(QK^T), then
    multiplying by g and renormalizing; the ordinary-softmax denominator
    cancels. For nonnegative gates this is also equivalent in the forward pass
    to softmax(QK^T / sqrt(d) + log(g)). Unlike taking log(g) after a hard
    threshold, multiplication preserves a nonzero derivative at g=0:

        d A_g[..., r] / d g[..., r] = A[..., r] / sum_j(A[..., j] g[..., j])

    Thus a hard-deleted edge contributes nothing to the forward message but can
    still receive the STE surrogate gradient from the CF objective. The
    diagonal is forced open, so every valid query has a positive normalization
    denominator. This implementation explicitly evaluates the standard
    MultiheadAttention projections because PyTorch's additive -inf mask path
    would again suppress gradients for hard-deleted edges.
    """
    b, n, d_model = x.shape
    if tuple(g.shape) != (b, n, n):
        raise ValueError(f"edge gate shape {tuple(g.shape)} != {(b, n, n)}")
    if tuple(mask.shape) != (b, n):
        raise ValueError(f"token mask shape {tuple(mask.shape)} != {(b, n)}")

    attn = block.attn
    if not attn.batch_first or not attn._qkv_same_embed_dim:
        raise ValueError("gated SetAttentionBlock requires batch_first, shared Q/K/V dims")
    if attn.in_proj_weight is None or attn.bias_k is not None or attn.bias_v is not None or attn.add_zero_attn:
        raise ValueError("unsupported MultiheadAttention projection configuration")
    if d_model != attn.embed_dim:
        raise ValueError(f"token dim {d_model} != attention dim {attn.embed_dim}")

    x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
    safe = mask.clone()
    # MHA cannot softmax a row whose keys are all masked. Its output is removed
    # below, so expose one temporary zero/padding key for such rows.
    safe[~mask.any(dim=1), 0] = True

    eye = torch.eye(n, device=x.device, dtype=torch.bool)
    # Preserve the model's invariant that self-edges are always available.
    g = torch.where(eye[None], torch.ones_like(g), g)

    # Match nn.MultiheadAttention's packed Q/K/V projections.
    qkv = F.linear(x, attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)
    nhead = attn.num_heads
    head_dim = d_model // nhead
    q = q.reshape(b, n, nhead, head_dim).transpose(1, 2)
    k = k.reshape(b, n, nhead, head_dim).transpose(1, 2)
    v = v.reshape(b, n, nhead, head_dim).transpose(1, 2)

    # Direct unnormalized attention x Gate x renormalization.
    # This is algebraically equivalent to:
    #   softmax(scores) * g / sum(softmax(scores) * g)
    # because the ordinary-softmax denominator cancels exactly.
    # Compute scores/weights in FP32 for stable exponentiation and reduction.
    scores = torch.matmul(
        q.float() * (head_dim ** -0.5), k.float().transpose(-2, -1)
    )

    # Exact key exclusion. Every sample has at least one safe key; for a
    # completely empty sample safe[:, 0] is enabled above and its output is
    # subsequently zeroed by the query mask.
    key_valid = safe[:, None, None, :]
    masked_scores = scores.masked_fill(~key_valid, -torch.inf)

    # Row-wise log-sum-exp stabilization. Detaching the row maximum is safe:
    # the common scale cancels in the normalized attention ratio.
    row_max = masked_scores.amax(dim=-1, keepdim=True).detach()
    unnormalized = torch.exp(masked_scores - row_max)

    # Crucial STE path: multiply the unnormalized positive attention weights
    # by g BEFORE normalization. For a hard-forward closed edge G_r=0,
    # d A_j / d G_r remains nonzero whenever the row has a retained edge.
    # Do not clamp g and do not use torch.where(g > 0, ...) on the Gate path.
    gated_weights = unnormalized * g[:, None, :, :].float()
    normalizer = gated_weights.sum(dim=-1, keepdim=True)
    tiny = torch.finfo(torch.float32).tiny
    attn_weights = gated_weights / normalizer.clamp_min(tiny)

    # Match MHA's attention-dropout placement: after gated normalization.
    attn_weights = attn_weights.to(dtype=v.dtype)
    attn_weights = F.dropout(
        attn_weights, p=float(attn.dropout), training=attn.training
    )
    message = torch.matmul(attn_weights, v)
    message = message.transpose(1, 2).contiguous().reshape(b, n, d_model)
    message = F.linear(message, attn.out_proj.weight, attn.out_proj.bias)

    h = block.attn_ln(x + block.drop(message))
    h = h.masked_fill(~mask.unsqueeze(-1), 0.0)
    h = block.ff_ln(h + block.drop(block.ff(h)))
    return h.masked_fill(~mask.unsqueeze(-1), 0.0)

def run_masked(model,x,mask,gates):
    """gates [B,L,N,N]. When None, identical to original Stage1."""
    for layer,block in enumerate(model.set_encoder):
        x=block(x,mask) if gates is None else block_with_edges(block,x,mask,gates[:,layer])
    return x

def forward_reference(model,batch,cf_edges=None):
    """Factual or single grouped-edge CF, all medication outputs + readouts.

    Returns projection tokens, valid mask, first FULL layer reference, [B,M]
    probabilities, [B,M,D] evidence readout, and [M,D] medication queries.
    Caller should wrap in torch.no_grad() and model.eval().
    """
    z,mask=inputs_and_mask(model,batch)
    ref_first=model.set_encoder[0](z,mask) if cf_edges is None else None
    h=run_masked(model,z,mask,cf_edges)
    logits, aux=model.decoder(model.med_prototypes,h,view_mask=mask,return_aux=True)
    return {'z':z,'mask':mask,'full_layer1':ref_first,
            'prob':logits.sigmoid(),'context':aux['evidence_context'],
            'q':aux['med_query'][0]}

class SharedEvidenceEdgeGate(nn.Module):
    """Evidence-only, directed, one-graph-per-admission edge selector.

    This is the DIRECTED extension of the scorer-matched shared Gate.
    No medication IDs, prototypes, queries, labels or drug readouts enter
    this Gate. The frozen medication decoder remains unchanged downstream.

    Directional scores (row target i reads column source j):
        u_i = tanh(node_l(evidence_i))       # receiving/target role
        v_j = tanh(source_l(evidence_j))     # sending/source role
        logit_ij = u_i^T v_j / sqrt(rank) + bias_l.

    Distinct target/source projections permit logit_ij != logit_ji.
    Note: a *purely symmetric* shared scorer cannot learn arbitrary directed
    relations by simply deleting the symmetric averaging line; its two node
    roles must be distinguishable. The two projections also keep the exact
    Gate trainable-parameter COUNT of the existing two-projection baselines.

    Crucially, stochastic Hard-Concrete draws are now independent for both
    off-diagonal directions; there is NO upper-triangle mirroring. Diagonal
    self-edges remain forced to one. Expected-L0 counts directed off-diagonal
    edges, normalized by the number of valid directed candidate edges.
    """
    def __init__(self, d_model=512, rank=32, n_layers=2, init_bias=2.5,
                 temp=0.33, gamma=-0.1, zeta=1.1):
        super().__init__()
        self.n_layers = int(n_layers)
        self.rank = int(rank)
        self.temp = float(temp)
        self.gamma = float(gamma)
        self.zeta = float(zeta)
        self.node = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, rank))
            for _ in range(n_layers)
        ])
        self.source = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, rank))
            for _ in range(n_layers)
        ])
        self.bias = nn.Parameter(torch.full((n_layers,), float(init_bias)))

    def layer_logits(self, layer, features, valid=None):
        """features [B,N,D] -> directional logits [B,N,N]."""
        receiver = torch.tanh(self.node[layer](features))
        sender = torch.tanh(self.source[layer](features))
        return (receiver @ sender.transpose(-1, -2)) / math.sqrt(self.rank) + self.bias[layer]

    def sample(self, logits, valid, training, hard_forward=False,
               return_hc_details=False):
        # logits [B,1,N,N], directional: entries (i,j) and (j,i) independent.
        b, c, n, _ = logits.shape
        if c != 1:
            raise ValueError(f"SharedEvidenceEdgeGate requires one graph, got C={c}")
        eye = torch.eye(n, device=logits.device, dtype=torch.bool)
        if training:
            u = torch.rand_like(logits).clamp_(1e-6, 1 - 1e-6)
            # Deliberately DO NOT mirror the upper triangle.
            u = torch.where(eye[None, None], torch.full_like(u, 0.5), u)
            s = torch.sigmoid((logits + torch.log(u) - torch.log1p(-u)) / self.temp)
            stretch_preclip = s * (self.zeta - self.gamma) + self.gamma
            soft_gate = stretch_preclip.clamp(0, 1)
            if hard_forward:
                hard_gate = (logits > 0).to(logits.dtype)
                gate = hard_gate + (soft_gate - soft_gate.detach())
            else:
                gate = soft_gate
            details = {
                'soft_gate': soft_gate,
                'stretch_preclip': stretch_preclip,
                'sigmoid_sample': s,
            } if return_hc_details else None
        else:
            gate = (logits > 0).to(logits.dtype)
            details = None

        # Self-connections stay on; invalid off-diagonal pairs are off.
        gate = torch.where(eye[None, None], torch.ones_like(gate), gate)
        gate = gate * valid[:, None].to(gate.dtype) + eye[None, None].to(gate.dtype)

        if return_hc_details:
            if not training or not hard_forward:
                raise ValueError('Hard-Concrete diagnostics require training=True and hard_forward=True')
            return gate, details
        return gate

    def expected_l0(self, logits, valid):
        """Expected fraction of active directed off-diagonal candidate edges."""
        prob = torch.sigmoid(logits - self.temp * math.log(-self.gamma / self.zeta))
        per_example = (prob * valid[:, None].to(prob.dtype)).sum(dim=(-1, -2))
        denom = valid.sum(dim=(-1, -2)).clamp(min=1)[:, None]
        return per_example / denom

    def forward(self, layer_inputs, mask, training=True, hard_forward=False,
                return_logits=False, return_hc_details=False):
        """One [B,1,L,N,N] directed graph per admission, no drug input."""
        if len(layer_inputs) != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} layer inputs")
        valid = valid_edges(mask)
        logits_all = torch.stack([
            self.layer_logits(layer, layer_inputs[layer], valid)
            for layer in range(self.n_layers)
        ], dim=1).unsqueeze(1)
        parts, l0, hc_soft, hc_stretch, hc_sigmoid = [], [], [], [], []
        for layer in range(self.n_layers):
            logits = logits_all[:, :, layer]
            if return_hc_details:
                part, details = self.sample(
                    logits, valid, training=training, hard_forward=hard_forward,
                    return_hc_details=True,
                )
                parts.append(part)
                hc_soft.append(details['soft_gate'])
                hc_stretch.append(details['stretch_preclip'])
                hc_sigmoid.append(details['sigmoid_sample'])
            else:
                parts.append(self.sample(
                    logits, valid, training=training, hard_forward=hard_forward,
                ))
            l0.append(self.expected_l0(logits, valid))
        gates = torch.stack(parts, dim=2)  # [B,1,L,N,N]
        expected_l0 = torch.stack(l0, dim=2).mean(dim=2)  # [B,1]
        if return_hc_details:
            details = {
                'soft_gate_by_layer': tuple(hc_soft),
                'stretch_preclip': torch.stack(hc_stretch, dim=2),
                'sigmoid_sample': torch.stack(hc_sigmoid, dim=2),
            }
            if return_logits:
                return gates, expected_l0, logits_all, details
            return gates, expected_l0, details
        if return_logits:
            return gates, expected_l0, logits_all
        return gates, expected_l0

def forward_shared_graph(model, z, mask, gates, checkpoint_blocks=False):
    """Apply ONE [B,L,N,N] evidence graph, then predict ALL medications.

    Unlike forward_drug_chunk, the evidence Set Transformer is executed once
    per admission, not once per medication. Medication prototypes remain only
    inside the original frozen decoder and are never passed to the Gate.
    """
    b, n, d = z.shape
    expected = (b, len(model.set_encoder), n, n)
    if tuple(gates.shape) != expected:
        raise ValueError(f"shared gates {tuple(gates.shape)} != {expected}")
    h = z
    for layer, block in enumerate(model.set_encoder):
        g = gates[:, layer]
        if checkpoint_blocks and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            h = checkpoint(
                lambda xx, gg, blk=block: block_with_edges(blk, xx, mask, gg),
                h, g, use_reentrant=False,
            )
        else:
            h = block_with_edges(block, h, mask, g)
    # Preserve the original medication decoder and all 151 medication queries.
    with math_sdpa_for_gate():
        logits, aux = model.decoder(
            model.med_prototypes, h, return_aux=True, view_mask=mask
        )
    return logits, aux["evidence_context"]

__all__ = [
    "Stage1MedicationPredictor", "SharedEvidenceEdgeGate", "forward_reference",
    "forward_shared_graph", "valid_edges", "block_with_edges", "inputs_and_mask",
]
