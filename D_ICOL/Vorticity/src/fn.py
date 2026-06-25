import torch
import numpy as np

def get_optimizer(model, config):

    from torch.optim import lr_scheduler
    # get optimizer

    opt = torch.optim.AdamW(model.parameters(),
                            lr=config['opt']['lr'],
                            weight_decay=config['opt']['weight_decay'])
    # LinearWarmup
    scheduler_warmup = lr_scheduler.LinearLR(
        opt,
        start_factor=0.5,
        end_factor=1.0,
        total_iters=config['opt']['warmup_epochs'],
        )
    # CosineAnnealing
    scheduler_cosine = lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=config['train']['num_epochs'] - config['opt']['warmup_epochs']
        )
    # CosineAnnealingLinearWithWarmup Scheduler
    opt_sch = lr_scheduler.SequentialLR(
        opt,
        schedulers=[scheduler_warmup, scheduler_cosine],
        milestones=[config['opt']['warmup_epochs']]
        )

    return opt, opt_sch

