# Copyrighth 2025 Pathway Technology, Inc.

import dataclasses
import math

import torch
import torch.nn.functional as F
from torch import nn


@dataclasses.dataclass
class BDHConfig:
    n_layer: int = 6
    n_embd: int = 256
    dropout: float = 0.1
    n_head: int = 4
    mlp_internal_dim_multiplier: int = 128
    vocab_size: int = 256


def get_freqs(n, theta, dtype):
    def quantize(t, q=2):
        return (t / q).floor() * q

    return (
        1.0
        / (theta ** (quantize(torch.arange(0, n, 1, dtype=dtype)) / n))
        / (2 * math.pi)
    )


class Attention(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        nh = config.n_head
        D = config.n_embd
        N = config.mlp_internal_dim_multiplier * D // nh
        self.freqs = torch.nn.Buffer(
            get_freqs(N, theta=2**16, dtype=torch.float32).view(1, 1, 1, N)
        )

    @staticmethod
    def phases_cos_sin(phases):
        phases = (phases % 1) * (2 * math.pi)
        phases_cos = torch.cos(phases)
        phases_sin = torch.sin(phases)
        return phases_cos, phases_sin

    @staticmethod
    def rope(phases, v):
        v_rot = torch.stack((-v[..., 1::2], v[..., ::2]), dim=-1).view(*v.size())
        phases_cos, phases_sin = Attention.phases_cos_sin(phases)
        return (v * phases_cos).to(v.dtype) + (v_rot * phases_sin).to(v.dtype)

    def forward(self, Q, K, V):
        assert self.freqs.dtype == torch.float32
        assert K is Q
        _, _, T, _ = Q.size()

        r_phases = (
            torch.arange(
                0,
                T,
                device=self.freqs.device,
                dtype=self.freqs.dtype,
            ).view(1, 1, -1, 1)
        ) * self.freqs
        QR = self.rope(r_phases, Q)
        KR = QR

        # Current attention
        scores = (QR @ KR.mT).tril(diagonal=-1)
        return scores @ V

    # Inside class Attention(torch.nn.Module):

    def forward_recurrent(self, x_sparse, x, state=None, t_offset=0):
        """
        Processes a single step or chunk updating the recurrent state.
        mathematically equivalent to the parallel forward() but O(1) memory.
        """
        # --- FIX: Define nh explicitly from config ---
        nh = self.config.n_head
        
        # x_sparse: (B, nh, T, N) -> Q and K
        # x: (B, 1, T, D) -> V
        
        # 1. Prepare Q, K
        Q = x_sparse
        # In this architecture, K is Q
        
        # 2. Apply RoPE (Rotary Positional Embeddings)
        _, _, T, _ = Q.size()
        
        # Create phases for the current timestep(s)
        r_phases = (
            torch.arange(
                t_offset,
                t_offset + T,
                device=self.freqs.device,
                dtype=self.freqs.dtype,
            ).view(1, 1, -1, 1)
        ) * self.freqs
        
        QR = self.rope(r_phases, Q)
        KR = QR 
        
        # 3. Recurrent Update & Output
        # State represents 'rho'
        
        if state is None:
            # Initialize state: Batch, Heads, N (internal), D (value dim)
            B = x.shape[0]
            # N = internal dim derived from x_sparse shape (B, nh, T, N)
            N = x_sparse.shape[-1]
            D = x.shape[-1]
            state = torch.zeros(B, nh, N, D, device=x.device, dtype=x.dtype)
            
        # Compute Output (using PREVIOUS state)
        # y = QR @ state
        y = QR @ state 
        
        # Update State
        # State += KR.T @ V
        # V (x): (B, 1, T, D) -> broadcast head dim -> (B, nh, T, D)
        V = x.expand(-1, nh, -1, -1)
        
        # Update: (B, nh, N, T) @ (B, nh, T, D) -> (B, nh, N, D)
        state_update = KR.transpose(-2, -1) @ V
        new_state = state + state_update
        
        return y, new_state


class BDH(nn.Module):
    def __init__(self, config: BDHConfig):
        super().__init__()
        assert config.vocab_size is not None
        self.config = config
        nh = config.n_head
        D = config.n_embd
        N = config.mlp_internal_dim_multiplier * D // nh
        self.decoder = nn.Parameter(torch.zeros((nh * N, D)).normal_(std=0.02))
        self.encoder = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))

        self.attn = Attention(config)

        self.ln = nn.LayerNorm(D, elementwise_affine=False, bias=False)
        self.embed = nn.Embedding(config.vocab_size, D)
        self.drop = nn.Dropout(config.dropout)
        self.encoder_v = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))

        self.lm_head = nn.Parameter(
            torch.zeros((D, config.vocab_size)).normal_(std=0.02)
        )
        self.lm_gate = nn.Parameter(torch.zeros((D, 1)).normal_(std=0.02))

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        C = self.config

        B, T = idx.size()
        D = C.n_embd
        nh = C.n_head
        N = D * C.mlp_internal_dim_multiplier // nh

        x = self.embed(idx).unsqueeze(1)

        # actually helps with training
        x = self.ln(x)  # B, 1, T, D

        for level in range(C.n_layer):
            x_latent = x @ self.encoder

            x_sparse = F.relu(x_latent)  # B, nh, T, N

            yKV = self.attn(
                Q=x_sparse,
                K=x_sparse,
                V=x,
            )
            yKV = self.ln(yKV)

            y_latent = yKV @ self.encoder_v
            y_sparse = F.relu(y_latent)
            xy_sparse = x_sparse * y_sparse  # B, nh, T, N

            xy_sparse = self.drop(xy_sparse)

            yMLP = (
                xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ self.decoder
            )  # B, 1, T, D
            y = self.ln(yMLP)
            x = self.ln(x + y)

        logits = x.view(B, T, D) @ self.lm_head
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
    
    def forward_step(self, idx, state_list=None, t_offset=0):
        """
        Forward pass for a single token (or chunk) maintaining state.
        state_list: A list of 'rho' states, one for each layer.
        """
        C = self.config
        B, T = idx.size()
        D = C.n_embd
        nh = C.n_head
        N = D * C.mlp_internal_dim_multiplier // nh

        # Init states if None
        if state_list is None:
            state_list = [None] * C.n_layer

        x = self.embed(idx).unsqueeze(1)
        x = self.ln(x) # B, 1, T, D
        
        new_state_list = []

        # --- FIX IS HERE ---
        for i in range(C.n_layer):
            prev_state = state_list[i]
            
            # Encoder (Linear projections)
            x_latent = x @ self.encoder
            x_sparse = F.relu(x_latent) # B, nh, T, N

            # Recurrent Attention
            yKV, next_state = self.attn.forward_recurrent(
                x_sparse, x, state=prev_state, t_offset=t_offset
            )
            new_state_list.append(next_state)
            
            yKV = self.ln(yKV) # Normalization

            # Value projection and MLP part
            y_latent = yKV @ self.encoder_v
            y_sparse = F.relu(y_latent)
            xy_sparse = x_sparse * y_sparse # Gating

            xy_sparse = self.drop(xy_sparse)

            # Output projection
            yMLP = xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ self.decoder
            
            y = self.ln(yMLP)
            x = self.ln(x + y) # Residual connection

        logits = x.view(B, T, D) @ self.lm_head
        return logits, new_state_list
    
    def get_token_losses(self, idx, targets):
        """
        Calculates loss for specific tokens (used for rationale generation).
        """
        logits, _ = self(idx) # Use standard parallel forward for short contexts (Backstory)
        logits_flat = logits.view(-1, logits.size(-1))
        targets_flat = targets.view(-1)
        # reduction='none' gives us the loss for EVERY word
        loss_per_token = F.cross_entropy(logits_flat, targets_flat, reduction='none')
        return loss_per_token.view(*targets.shape)
