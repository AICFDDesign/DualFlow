import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
from einops import rearrange
import os
import json
import math


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class SwiGLU(nn.Module):
    """SwiGLU activation function.

    Reference: https://arxiv.org/abs/2002.05202
    Used in Llama and PaLM for better performance than GELU.

    SwiGLU(x) = Swish(xW) ⊗ (xV)
    where Swish(x) = x * sigmoid(x)
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        # SwiGLU uses 2/3 * d_ff for the gate and up projections
        # to keep parameter count similar to standard FFN
        self.w1 = nn.Linear(d_model, d_ff, bias=False)  # Gate projection
        self.w2 = nn.Linear(d_ff, d_model, bias=False)  # Down projection
        self.w3 = nn.Linear(d_model, d_ff, bias=False)  # Up projection
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: Swish(xW1) ⊗ (xW3), then project down with W2
        swish_gate = F.silu(self.w1(x))  # Swish = SiLU in PyTorch
        x_up = self.w3(x)
        x = swish_gate * x_up
        x = self.w2(x)
        x = self.dropout(x)
        return x


class SpatioTemporalBlock(nn.Module):
    """Factorized Space-Time Attention Block with RMSNorm and SwiGLU.

    Separates spatial attention (within each frame) and temporal attention (across frames).
    This design preserves 2D spatial structure while modeling temporal dynamics.
    Uses RMSNorm and SwiGLU for better performance (same as Llama).
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        # Spatial attention (within each frame)
        self.spatial_norm = RMSNorm(d_model, eps=eps)
        self.spatial_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

        # Temporal attention (across frames)
        self.temporal_norm = RMSNorm(d_model, eps=eps)
        self.temporal_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

        # Feed-forward network with SwiGLU
        self.ff_norm = RMSNorm(d_model, eps=eps)
        self.ff = SwiGLU(d_model, d_ff, dropout=dropout)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        temporal_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass with factorized space-time attention.

        Args:
            x: Input tensor [B, T, N, D] where N=H*W, D=d_model
            temporal_mask: Causal mask for temporal attention [T, T]

        Returns:
            Output tensor [B, T, N, D]
        """
        B, T, N, D = x.shape

        # 1. Spatial Attention (within each frame, no causal mask)
        x_spatial = rearrange(x, 'b t n d -> (b t) n d')
        x_spatial = self.spatial_norm(x_spatial)
        x_spatial_attn, _ = self.spatial_attn(
            x_spatial, x_spatial, x_spatial,
            attn_mask=None,  # No causal mask for spatial attention
            need_weights=False
        )
        x_spatial_attn = self.dropout(x_spatial_attn)
        x = x + rearrange(x_spatial_attn, '(b t) n d -> b t n d', b=B, t=T)

        # 2. Temporal Attention (across frames, with causal mask)
        x_temporal = rearrange(x, 'b t n d -> (b n) t d')
        x_temporal = self.temporal_norm(x_temporal)
        x_temporal_attn, _ = self.temporal_attn(
            x_temporal, x_temporal, x_temporal,
            attn_mask=temporal_mask,  # Causal mask: current frame can only see past
            need_weights=False
        )
        x_temporal_attn = self.dropout(x_temporal_attn)
        x = x + rearrange(x_temporal_attn, '(b n) t d -> b t n d', b=B, n=N)

        # 3. Feed-Forward Network
        x_ff = self.ff_norm(x)
        x = x + self.ff(x_ff)

        return x


class SpatioTemporalViT(nn.Module):
    """Vision Transformer with Factorized Space-Time Attention for turbulent flow prediction.

    This model preserves 2D spatial structure of tokenized flow fields while modeling
    temporal dynamics through separate spatial and temporal attention mechanisms.
    """

    def __init__(self, config: Dict):
        super().__init__()
        self.config = config

        # Model dimensions
        self.vocab_size = config['vocab_size']
        self.d_model = config['d_model']
        self.n_layers = config['n_layers']
        self.n_heads = config['n_heads']
        self.d_ff = config['d_ff']
        self.dropout = config['dropout']
        self.max_seq_len = config['max_seq_len']
        self.rms_norm_eps = config.get('rms_norm_eps', 1e-6)

        # Spatial shape [H, W]
        self.spatial_shape = config.get('spatial_shape', [10, 24])
        self.H, self.W = self.spatial_shape
        self.N = self.H * self.W  


        # Token embedding
        self.token_embedding = nn.Embedding(self.vocab_size, self.d_model)

        # Positional embeddings
        # Spatial: learnable 2D positional encoding for H×W grid
        self.spatial_pos_embed = nn.Parameter(torch.randn(1, 1, self.N, self.d_model))
        nn.init.trunc_normal_(self.spatial_pos_embed, std=0.02)

        # Temporal: learnable 1D positional encoding for time steps
        self.temporal_pos_embed = nn.Parameter(torch.randn(1, self.max_seq_len, 1, self.d_model))
        nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)

        # Dropout
        self.embed_dropout = nn.Dropout(self.dropout)

        # Transformer blocks with RMSNorm and SwiGLU
        self.blocks = nn.ModuleList([
            SpatioTemporalBlock(self.d_model, self.n_heads, self.d_ff, self.dropout, self.rms_norm_eps)
            for _ in range(self.n_layers)
        ])

        # Output head with RMSNorm
        self.output_norm = RMSNorm(self.d_model, eps=self.rms_norm_eps)
        self.output_head = nn.Linear(self.d_model, self.vocab_size)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights following standard practice."""
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.trunc_normal_(module.weight, std=0.02)
        elif isinstance(module, (nn.LayerNorm, RMSNorm)):
            nn.init.ones_(module.weight)
            if hasattr(module, 'bias') and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _create_causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        """Create causal mask for temporal attention.

        Args:
            T: Number of time steps
            device: Device to create mask on

        Returns:
            Causal mask [T, T] where mask[i,j]=True means position i cannot attend to j
        """
        # Upper triangular matrix (diagonal=1 means diagonal is also masked)
        # mask[i,j] = True if i < j (cannot see future)
        mask = torch.triu(torch.ones(T, T, device=device), diagonal=1).bool()
        return mask

    def prepare_sequence(
        self,
        sequences: torch.Tensor,
        context_sequences: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Prepare input sequence with special tokens and context trajectories.

        Args:
            sequences: Target sequence [B, T, H, W]
            context_sequences: Context trajectories [B, K, T, H, W] (optional)

        Returns:
            Prepared sequence [B, T_total, H, W] where:
            - Without context: T_total = T
            - With K contexts: T_total = 1 + K*(T+2) + (T+2) + 1
        """
        B, T, H, W = sequences.shape
        device = sequences.device

        if context_sequences is None:
            # No context: return sequences as-is
            return sequences

        K = context_sequences.shape[1]  # Number of context trajectories

        # Create special token frames (filled with special token IDs)
        bos_frame = torch.full((B, 1, H, W), self.bos_token_id, dtype=sequences.dtype, device=device)
        bot_frame = torch.full((B, 1, H, W), self.bot_token_id, dtype=sequences.dtype, device=device)
        eot_frame = torch.full((B, 1, H, W), self.eot_token_id, dtype=sequences.dtype, device=device)
        eos_frame = torch.full((B, 1, H, W), self.eos_token_id, dtype=sequences.dtype, device=device)

        # Build context parts: [BOT] ctx_k [EOT] for each context
        context_parts = []
        for k in range(K):
            context_parts.append(torch.cat([
                bot_frame,
                context_sequences[:, k, :, :, :],  # [B, T, H, W]
                eot_frame
            ], dim=1))  # [B, T+2, H, W]
        context_parts = torch.cat(context_parts, dim=1)  # [B, K*(T+2), H, W]

        # Build target part: [BOT] target [EOT]
        target_part = torch.cat([
            bot_frame,
            sequences,
            eot_frame
        ], dim=1)  # [B, T+2, H, W]

        # Final sequence: [BOS] context_parts target_part [EOS]
        input_sequence = torch.cat([
            bos_frame,      # [B, 1, H, W]
            context_parts,  # [B, K*(T+2), H, W]
            target_part,    # [B, T+2, H, W]
            eos_frame       # [B, 1, H, W]
        ], dim=1)  # [B, 1+K*(T+2)+(T+2)+1, H, W]

        return input_sequence

    def forward(
        self,
        sequences: torch.Tensor,
        context_sequences: Optional[torch.Tensor] = None,
        return_loss: bool = True,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through the model.

        Args:
            sequences: Input token sequences [B, T, H, W]
            context_sequences: Context trajectories [B, K, T, H, W] (optional, ignored in no-context mode)
            return_loss: Whether to compute loss
            labels: Target labels [B, T, H, W] (if return_loss=True)

        Returns:
            Dictionary containing:
                - logits: [B, T, H*W, vocab_size]
                - loss: scalar (if return_loss=True)
        """
        B, T, H, W = sequences.shape
        assert H == self.H and W == self.W, f"Expected spatial shape {self.spatial_shape}, got [{H}, {W}]"

        device = sequences.device

        # No context mode: use sequences directly
        input_sequence = sequences  # [B, T, H, W]
        T_total = T

        # Flatten spatial dimensions: [B, T, H, W] -> [B, T, N]
        input_sequence_flat = rearrange(input_sequence, 'b t h w -> b t (h w)')

        # Token embedding: [B, T, N] -> [B, T, N, D]
        x = self.token_embedding(input_sequence_flat)

        # Add positional embeddings
        x = x + self.spatial_pos_embed  # Broadcast: [1, 1, N, D] -> [B, T, N, D]

        # Temporal positional embedding
        if T_total > self.max_seq_len:
            # Use modulo indexing for sequences longer than max_seq_len
            temporal_pos = self.temporal_pos_embed[:, :self.max_seq_len, :, :].repeat(1, (T_total // self.max_seq_len) + 1, 1, 1)[:, :T_total, :, :]
        else:
            temporal_pos = self.temporal_pos_embed[:, :T_total, :, :]
        x = x + temporal_pos
        x = self.embed_dropout(x)

        # Create simple causal mask (no context)
        temporal_mask = self._create_causal_mask(T, device)

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x, temporal_mask=temporal_mask)

        # Output head
        x = self.output_norm(x)
        logits = self.output_head(x)  # [B, T, N, vocab_size]

        # Compute loss
        loss = None
        if return_loss:
            if labels is None:
                # Use original sequences as labels
                labels = rearrange(sequences, 'b t h w -> b t (h w)')
            else:
                labels = rearrange(labels, 'b t h w -> b t (h w)')

            # Autoregressive offset: predict next token
            # logits[:, :-1] predicts labels[:, 1:]
            # This means: given tokens at time t, predict tokens at time t+1
            shift_logits = logits[:, :-1, :, :].contiguous()  # [B, T-1, N, vocab_size]
            shift_labels = labels[:, 1:, :].contiguous()      # [B, T-1, N]

            # Flatten for cross entropy: [B*(T-1)*N, vocab_size] and [B*(T-1)*N]
            logits_flat = rearrange(shift_logits, 'b t n v -> (b t n) v')
            labels_flat = rearrange(shift_labels, 'b t n -> (b t n)')

            loss = nn.functional.cross_entropy(
                logits_flat,
                labels_flat,
            )

        return {
            'logits': logits,
            'loss': loss
        }

    @torch.no_grad()
    def generate(
        self,
        context_frames: torch.Tensor,
        context_trajectories: Optional[torch.Tensor] = None,
        num_frames: int = 10,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None
    ) -> torch.Tensor:
        """Autoregressively generate future frames (no context mode).

        Args:
            context_frames: Initial frames [B, T_init, H, W]
            context_trajectories: Ignored in no-context mode
            num_frames: Number of frames to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Nucleus sampling

        Returns:
            Generated frames [B, num_frames, H, W]
        """
        self.eval()
        B, T_init, H, W = context_frames.shape
        device = context_frames.device

        # Start with initial frames
        generated = context_frames.clone()  # [B, T_init, H, W]

        for _ in range(num_frames):
            # Take last max_seq_len frames as context
            current_seq = generated[:, -self.max_seq_len:, :, :]  # [B, T', H, W]

            # Forward pass (no context)
            outputs = self.forward(
                current_seq,
                context_sequences=None,
                return_loss=False
            )
            logits = outputs['logits']  # [B, T', N, vocab_size]

            # Get logits for the last frame
            next_frame_logits = logits[:, -1, :, :]  # [B, N, vocab_size]

            # Apply temperature
            next_frame_logits = next_frame_logits / temperature

            # Apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(next_frame_logits, min(top_k, next_frame_logits.size(-1)))
                next_frame_logits[next_frame_logits < v[:, :, [-1]]] = -float('Inf')

            # Apply top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(next_frame_logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, :, 1:] = sorted_indices_to_remove[:, :, :-1].clone()
                sorted_indices_to_remove[:, :, 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(2, sorted_indices, sorted_indices_to_remove)
                next_frame_logits[indices_to_remove] = -float('Inf')

            # Sample from the distribution
            probs = torch.softmax(next_frame_logits, dim=-1)  # [B, N, vocab_size]
            next_frame_tokens = torch.multinomial(
                rearrange(probs, 'b n v -> (b n) v'),
                num_samples=1
            )  # [B*N, 1]
            next_frame_tokens = rearrange(next_frame_tokens, '(b n) 1 -> b n', b=B)  # [B, N]

            # Reshape to [B, H, W]
            next_frame = rearrange(next_frame_tokens, 'b (h w) -> b h w', h=H, w=W)

            # Append to generated sequence
            generated = torch.cat([generated, next_frame.unsqueeze(1)], dim=1)  # [B, T+1, H, W]

        # Return only the newly generated frames
        return generated[:, T_init:, :, :]  # [B, num_frames, H, W]

    def save_pretrained(self, save_directory: str, **kwargs):
        """Save the model to a directory."""
        os.makedirs(save_directory, exist_ok=True)

        # Save model weights
        model_path = os.path.join(save_directory, 'pytorch_model.bin')
        torch.save(self.state_dict(), model_path)

        # Save config
        config_path = os.path.join(save_directory, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)

    @classmethod
    def from_pretrained(cls, pretrained_model_path: str, **kwargs):
        """Load a pretrained model from a directory."""
        # Load config
        config_path = os.path.join(pretrained_model_path, 'config.json')
        with open(config_path, 'r') as f:
            config = json.load(f)

        # Create model
        model = cls(config)

        # Load weights
        model_path = os.path.join(pretrained_model_path, 'pytorch_model.bin')
        state_dict = torch.load(model_path, map_location='cpu')
        model.load_state_dict(state_dict)

        print(f"Model loaded from {pretrained_model_path}")
        return model

    def get_num_params(self) -> int:
        """Get the number of parameters in the model."""
        return sum(p.numel() for p in self.parameters())

    def get_num_trainable_params(self) -> int:
        """Get the number of trainable parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
