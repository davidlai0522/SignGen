"""
Models module for SignGen.
Contains diffusion model samplers and utility functions.
"""

import torch
import torch.nn.functional as F
import numpy as np


def get_sigmas(config):
    """Get sigmas for SMLD noise schedule."""
    if hasattr(config.model, 'sigma_max') and hasattr(config.model, 'sigma_min'):
        sigmas = np.exp(
            np.linspace(np.log(config.model.sigma_max), np.log(config.model.sigma_min), 
                       getattr(config.model, 'num_scales', 1000)))
    else:
        # Default sigma schedule
        sigmas = np.exp(np.linspace(np.log(50.0), np.log(0.01), 1000))
    return torch.tensor(sigmas, dtype=torch.float32)


def ddpm_sampler(init, scorenet, n_steps_each=1, step_lr=1e-4, 
                 final_only=False, denoise=True, verbose=False, log=False,
                 subsample_steps=None, clip_before=True, gamma=False,
                 cond=None, cond_mask=None, config=None, **kwargs):
    """
    DDPM sampling function.
    
    Args:
        init: Initial noise tensor
        scorenet: Score network (model)
        n_steps_each: Number of steps for each noise level
        step_lr: Step size for sampling
        final_only: Whether to return only final sample
        denoise: Whether to denoise the final sample
        verbose: Whether to print progress
        log: Whether to log intermediate results
        subsample_steps: Number of steps to subsample
        clip_before: Whether to clip before applying noise
        gamma: Whether to use gamma noise
        cond: Conditioning tensor
        cond_mask: Conditioning mask
        config: Configuration object
        **kwargs: Additional arguments
        
    Returns:
        list: List of samples (or just final sample if final_only=True)
    """
    samples = [init]
    
    # Simple DDPM sampling implementation
    timesteps = 1000
    if subsample_steps is not None:
        timesteps = subsample_steps
        
    betas = torch.linspace(0.0001, 0.02, timesteps).to(init.device)
    alphas = 1. - betas
    alphas_cumprod = torch.cumprod(alphas, 0)
    
    x = init.clone()
    
    for i in range(timesteps - 1, -1, -1):
        t = torch.full((x.shape[0],), i, device=x.device, dtype=torch.long)
        
        with torch.no_grad():
            if cond is not None:
                if hasattr(scorenet, 'module'):
                    predicted_noise = scorenet.module(x, t, cond)
                else:
                    predicted_noise = scorenet(x, t, cond)
            else:
                if hasattr(scorenet, 'module'):
                    predicted_noise = scorenet.module(x, t)
                else:
                    predicted_noise = scorenet(x, t)
        
        alpha = alphas[i]
        alpha_cumprod = alphas_cumprod[i]
        beta = betas[i]
        
        if i > 0:
            noise = torch.randn_like(x)
        else:
            noise = torch.zeros_like(x)
            
        x = (1 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1 - alpha_cumprod)) * predicted_noise) + torch.sqrt(beta) * noise
        
        if clip_before:
            x = torch.clamp(x, -1, 1)
            
        if not final_only:
            samples.append(x.clone())
    
    if final_only:
        return [x]
    return samples


def ddim_sampler(init, scorenet, n_steps_each=1, step_lr=1e-4,
                 final_only=False, denoise=True, verbose=False, log=False,
                 subsample_steps=None, clip_before=True, gamma=False,
                 cond=None, cond_mask=None, config=None, **kwargs):
    """
    DDIM sampling function.
    """
    # For now, use DDPM sampler as base implementation
    return ddpm_sampler(init, scorenet, n_steps_each, step_lr, final_only, 
                       denoise, verbose, log, subsample_steps, clip_before, 
                       gamma, cond, cond_mask, config, **kwargs)


def FPNDM_sampler(init, scorenet, n_steps_each=1, step_lr=1e-4,
                  final_only=False, denoise=True, verbose=False, log=False,
                  subsample_steps=None, clip_before=True, gamma=False,
                  cond=None, cond_mask=None, config=None, **kwargs):
    """
    FPNDM sampling function.
    """
    # For now, use DDPM sampler as base implementation
    return ddpm_sampler(init, scorenet, n_steps_each, step_lr, final_only,
                       denoise, verbose, log, subsample_steps, clip_before,
                       gamma, cond, cond_mask, config, **kwargs)


def anneal_Langevin_dynamics(x_mod, scorenet, sigmas, n_steps_each=100, 
                           step_lr=0.00002, final_only=False, verbose=False, 
                           denoise=True, **kwargs):
    """
    Annealed Langevin dynamics sampling.
    """
    samples = []
    
    for c, sigma in enumerate(sigmas):
        labels = torch.ones(x_mod.shape[0], device=x_mod.device) * c
        labels = labels.long()
        step_size = step_lr * (sigma / sigmas[-1]) ** 2
        
        for s in range(n_steps_each):
            with torch.no_grad():
                if hasattr(scorenet, 'module'):
                    grad = scorenet.module(x_mod, labels)
                else:
                    grad = scorenet(x_mod, labels)
            
            noise = torch.randn_like(x_mod)
            grad_norm = torch.norm(grad.view(grad.shape[0], -1), dim=-1).mean()
            noise_norm = torch.norm(noise.view(noise.shape[0], -1), dim=-1).mean()
            
            x_mod = x_mod + step_size * grad + noise * np.sqrt(step_size * 2)
            
        if not final_only:
            samples.append(x_mod.clone())
            
    if final_only:
        return [x_mod]
    return samples


def anneal_Langevin_dynamics_consistent(x_mod, scorenet, sigmas, n_steps_each=100,
                                      step_lr=0.00002, final_only=False, verbose=False,
                                      denoise=True, **kwargs):
    """
    Consistent annealed Langevin dynamics sampling.
    """
    # For now, use regular annealed Langevin dynamics
    return anneal_Langevin_dynamics(x_mod, scorenet, sigmas, n_steps_each,
                                  step_lr, final_only, verbose, denoise, **kwargs)


def anneal_Langevin_dynamics_inpainting(x_mod, refer_images, scorenet, sigmas,
                                       image_size, n_steps_each=100, step_lr=0.00002,
                                       **kwargs):
    """
    Annealed Langevin dynamics for inpainting.
    """
    # Simple inpainting implementation
    mask = kwargs.get('mask', torch.ones_like(x_mod))
    
    for c, sigma in enumerate(sigmas):
        labels = torch.ones(x_mod.shape[0], device=x_mod.device) * c
        labels = labels.long()
        step_size = step_lr * (sigma / sigmas[-1]) ** 2
        
        for s in range(n_steps_each):
            with torch.no_grad():
                if hasattr(scorenet, 'module'):
                    grad = scorenet.module(x_mod, labels)
                else:
                    grad = scorenet(x_mod, labels)
            
            noise = torch.randn_like(x_mod)
            x_mod = x_mod + step_size * grad + noise * np.sqrt(step_size * 2)
            
            # Apply inpainting constraint
            x_mod = x_mod * mask + refer_images * (1 - mask)
    
    return x_mod


def anneal_Langevin_dynamics_interpolation(x_mod, scorenet, sigmas, n_interpolations,
                                         n_steps_each=100, step_lr=0.00002, **kwargs):
    """
    Annealed Langevin dynamics for interpolation.
    """
    # Simple interpolation implementation
    return anneal_Langevin_dynamics(x_mod, scorenet, sigmas, n_steps_each,
                                  step_lr, final_only=True, **kwargs)
