"""
Exponential Moving Average (EMA) for model parameters
Helps stabilize training and improve generation quality
@wangliang
"""

import torch
import torch.nn as nn
from copy import deepcopy


class EMA:
    """
    Exponential Moving Average of model parameters.

    Args:
        model: The model to track
        decay: EMA decay rate (default: 0.9999)
        update_after_step: Start EMA updates after this many steps (default: 0)
        update_every: Update EMA every N steps (default: 1)
    """
    def __init__(self, model, decay=0.9999, update_after_step=0, update_every=1):
        self.decay = decay
        self.update_after_step = update_after_step
        self.update_every = update_every
        self.step = 0

        # Create shadow parameters (EMA copy)
        self.shadow_params = []
        self.collected_params = []

        # Store model reference
        self.model = model

        # Initialize shadow parameters
        for param in model.parameters():
            if param.requires_grad:
                self.shadow_params.append(param.data.clone())
            else:
                self.shadow_params.append(None)

    def update(self):
        """Update EMA parameters"""
        self.step += 1

        # Only update after specified steps and at specified intervals
        if self.step <= self.update_after_step:
            return

        if self.step % self.update_every != 0:
            return

        # Calculate actual decay (ramp up from 0 to target decay)
        decay = min(self.decay, (1 + self.step) / (10 + self.step))

        # Update shadow parameters
        one_minus_decay = 1.0 - decay

        with torch.no_grad():
            for i, param in enumerate(self.model.parameters()):
                if param.requires_grad and self.shadow_params[i] is not None:
                    self.shadow_params[i].mul_(decay).add_(
                        param.data, alpha=one_minus_decay
                    )

    def apply_shadow(self):
        """Apply EMA parameters to model (for inference/validation)"""
        self.collected_params = []
        for i, param in enumerate(self.model.parameters()):
            if param.requires_grad and self.shadow_params[i] is not None:
                self.collected_params.append(param.data.clone())
                param.data.copy_(self.shadow_params[i])
            else:
                self.collected_params.append(None)

    def restore(self):
        """Restore original model parameters (after inference/validation)"""
        for i, param in enumerate(self.model.parameters()):
            if param.requires_grad and self.collected_params[i] is not None:
                param.data.copy_(self.collected_params[i])
        self.collected_params = []

    def state_dict(self):
        """Return state dict for checkpointing"""
        return {
            'decay': self.decay,
            'step': self.step,
            'shadow_params': self.shadow_params,
            'update_after_step': self.update_after_step,
            'update_every': self.update_every,
        }

    def load_state_dict(self, state_dict):
        """Load state dict from checkpoint"""
        self.decay = state_dict['decay']
        self.step = state_dict['step']
        self.shadow_params = state_dict['shadow_params']
        self.update_after_step = state_dict.get('update_after_step', 0)
        self.update_every = state_dict.get('update_every', 1)

    def to(self, device):
        """Move EMA parameters to device"""
        self.shadow_params = [
            p.to(device) if p is not None else None
            for p in self.shadow_params
        ]
        return self


class EMAWrapper(nn.Module):
    """
    Wrapper that provides easy access to both training and EMA models.
    Useful for inference and evaluation.
    """
    def __init__(self, model, ema):
        super().__init__()
        self.model = model
        self.ema = ema

    def forward(self, *args, use_ema=False, **kwargs):
        """
        Forward pass with option to use EMA parameters

        Args:
            use_ema: If True, use EMA parameters for forward pass
        """
        if use_ema:
            self.ema.apply_shadow()
            output = self.model(*args, **kwargs)
            self.ema.restore()
            return output
        else:
            return self.model(*args, **kwargs)
