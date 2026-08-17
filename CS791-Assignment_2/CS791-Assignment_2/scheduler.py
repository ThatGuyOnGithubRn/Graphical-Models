# scheduler.py
import torch
import math

class NoiseSchedulerDDPM():
    """
    Noise scheduler for the DDPM model.
    This object sets up all the constants like alpha, beta, etc. required for the DDPM model.
    """
    def __init__(self, num_timesteps=1000, schedule_type="linear", beta_start=0.0001, beta_end=0.02):
        self.num_timesteps = num_timesteps
        self.schedule_type = schedule_type
        self.beta_start = beta_start
        self.beta_end = beta_end

        if schedule_type == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        elif schedule_type == "cosine":
            self.betas = self._cosine_schedule()
        else:
            raise NotImplementedError(f"{schedule_type} scheduler is not implemented")

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])
        
        # Pre-calculate useful terms for forward diffusion
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # Pre-calculate terms for reverse diffusion (sampling)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)

    def _cosine_schedule(self, s=0.008):
        """
        Creates a cosine variance schedule as described in Nichol and Dhariwal (2021).
        """
        steps = self.num_timesteps + 1
        t = torch.linspace(0, self.num_timesteps, steps, dtype=torch.float32)
        f_t = torch.cos(((t / self.num_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = f_t / f_t[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0, 0.999)

    def __len__(self):
        return self.num_timesteps

class MaskSchedulerD3PM():
    """
    Mask scheduler for Discrete Diffusion (D3PM) models.
    """
    def __init__(self, num_timesteps=1000, mask_type="linear", **kwargs):
        self.num_timesteps = num_timesteps
        self.mask_type = mask_type
        if mask_type == "linear": self.init_linear_schedule()
        elif mask_type == "cosine": self.init_cosine_schedule(**kwargs)
        else: raise NotImplementedError(f"{mask_type} mask scheduler is not implemented")
        self.alpha_bar = torch.cat([torch.tensor([1.0]), self.alpha_bar])

    def init_linear_schedule(self):
        self.alpha_bar = 1. - torch.linspace(1./self.num_timesteps, 1.0, self.num_timesteps)

    def init_cosine_schedule(self, s=0.008):
        steps = self.num_timesteps + 1
        t = torch.linspace(0, self.num_timesteps, steps)
        f_t = torch.cos(((t / self.num_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        self.alpha_bar = f_t / f_t[0]
        self.alpha_bar = self.alpha_bar[1:]

    def __len__(self):
        return self.num_timesteps