# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

# DAO regularization implementation
# Copyright (c) 2026 OrthogonalityTraj authors.

"""Loss functions used in the paper
"Elucidating the Design Space of Diffusion-Based Generative Models"."""

import torch
import math
from torch_utils import persistence

#----------------------------------------------------------------------------
# Loss function corresponding to the variance preserving (VP) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VPLoss:
    def __init__(self, beta_d=19.9, beta_min=0.1, epsilon_t=1e-5):
        self.beta_d = beta_d
        self.beta_min = beta_min
        self.epsilon_t = epsilon_t

    def __call__(self, net, images, labels, augment_pipe=None):
        rnd_uniform = torch.rand([images.shape[0], 1, 1, 1], device=images.device)
        sigma = self.sigma(1 + rnd_uniform * (self.epsilon_t - 1))
        weight = 1 / sigma ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

    def sigma(self, t):
        t = torch.as_tensor(t)
        return ((0.5 * self.beta_d * (t ** 2) + self.beta_min * t).exp() - 1).sqrt()

#----------------------------------------------------------------------------
# Loss function corresponding to the variance exploding (VE) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VELoss:
    def __init__(self, sigma_min=0.02, sigma_max=100):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def __call__(self, net, images, labels, augment_pipe=None):
        rnd_uniform = torch.rand([images.shape[0], 1, 1, 1], device=images.device)
        sigma = self.sigma_min * ((self.sigma_max / self.sigma_min) ** rnd_uniform)
        weight = 1 / sigma ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

#----------------------------------------------------------------------------
# Improved loss function proposed in the paper "Elucidating the Design Space
# of Diffusion-Based Generative Models" (EDM).

@persistence.persistent_class
class EDMLoss:
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, net, images, labels=None, augment_pipe=None):
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

#----------------------------------------------------------------------------

@persistence.persistent_class
class DempPenaltyEDMLoss:
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5,
                 ref_pkl=None,            # early-checkpoint pickle (phi_pop proxy)
                 data_zip=None,           # training dataset zip (for phi_emp calculation and side batch)
                 n_train=2048,
                 c_pen=0.3,               # penalty stength
                 n_pen=32,                # side-batch size for the penalty
                 sigma_lo=0.2,            # penalty sigma range (low and high)
                 sigma_hi=2.0):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data
        self.ref_pkl = ref_pkl
        self.data_zip = data_zip
        self.n_train = n_train
        self.c_pen = c_pen
        self.n_pen = n_pen
        self.sigma_lo = sigma_lo
        self.sigma_hi = sigma_hi
        self._ref_net = None
        self._train_imgs = None           # (N,C,H,W)
        self._train_flat = None           # (N, C*H*W)

        self.b_scale = 0.1 # Added for quadratic
        
    # --- lazy loaders -------------------------------------------------------
    def _ensure_loaded(self, device):
        if self._ref_net is None:
            import pickle as _pkl
            import dnnlib
            with dnnlib.util.open_url(self.ref_pkl) as f:
                data = _pkl.load(f)
            key = 'ema' if data.get('ema') is not None else 'model'
            self._ref_net = data[key].to(device).eval().requires_grad_(False)
        if self._train_imgs is None:
            from training.dataset import ImageFolderDataset
            ds = ImageFolderDataset(self.data_zip, max_size=self.n_train,
                                    use_labels=True)
            imgs, labs = [], []
            for i in range(len(ds)):
                img, lab = ds[i]                      # uint8 CHW, label
                imgs.append(torch.from_numpy(img))
                labs.append(torch.from_numpy(lab) if hasattr(lab, 'shape') else torch.tensor(lab))
            x = torch.stack(imgs).float() / 127.5 - 1.0
            self._train_imgs = x.to(device)
            self._train_flat = x.reshape(x.shape[0], -1).to(device)
            self._train_labels = torch.stack(labs).float().to(device)

    def __getstate__(self):
        st = dict(self.__dict__)
        st['_ref_net'] = None
        st['_train_imgs'] = None
        st['_train_flat'] = None
        return st

    # --- closed-form empirical denoiser phi_emp at per-sample sigma ---------------
    @torch.no_grad()
    def _fstar(self, x_noisy, sigma):
        B = x_noisy.shape[0]
        xf = x_noisy.reshape(B, -1)
        d2 = torch.cdist(xf, self._train_flat) ** 2
        logw = -d2 / (2 * sigma.reshape(B, 1) ** 2)
        logw = logw - logw.max(dim=1, keepdim=True).values
        w = torch.softmax(logw, dim=1)
        return (w @ self._train_flat).reshape(x_noisy.shape)

    # --- main ----------------------------------------------------------------
    def __call__(self, net, images, labels=None, augment_pipe=None):
        # ---------- standard EDM loss on the main batch ----------
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)

        # ---------- d_emp penalty on a side batch ----------------------
        if self.c_pen > 0:
            self._ensure_loaded(images.device)
            dev = images.device
            Bp = self.n_pen

            # plain training images
            idx = torch.randint(self._train_imgs.shape[0], (Bp,), device=dev)
            y_p = self._train_imgs[idx]

            # sigma sampled log-uniformly inside the penalty range
            u = torch.rand([Bp, 1, 1, 1], device=dev)
            log_lo, log_hi = math.log(self.sigma_lo), math.log(self.sigma_hi)
            sig_p = torch.exp(log_lo + u * (log_hi - log_lo))
            w_p = (sig_p ** 2 + self.sigma_data ** 2) / (sig_p * self.sigma_data) ** 2

            x_p = y_p + torch.randn_like(y_p) * sig_p
            # labels for the side batch
            if labels is not None:
                lab_p = torch.zeros([Bp, labels.shape[1]], device=dev, dtype=labels.dtype)
            else:
                lab_p = None

            D_p = net(x_p, sig_p, lab_p, augment_labels=None)     # grads flow
            with torch.no_grad():
                D_ref = self._ref_net(x_p, sig_p, lab_p, augment_labels=None).float()
                fstar = self._fstar(x_p, sig_p)
                demp = fstar - D_ref
                demp_flat = demp.reshape(Bp, -1)
                demp_hat = (demp_flat /
                            (demp_flat.norm(dim=1, keepdim=True) + 1e-30)
                            ).reshape(demp.shape)
                # adaptive penalty strength
                resid_norm = (w_p.reshape(Bp, -1) *
                              (D_p - y_p).reshape(Bp, -1)).norm(dim=1)   # (Bp,)
                lam = self.c_pen * 2.0 * resid_norm                      # (Bp,)

            proj = ((D_p - D_ref) * demp_hat).reshape(Bp, -1).sum(dim=1)  # (Bp,)
            #### Simpler only ReLU implementation ####
            # pen_total = (torch.relu(proj) * lam).sum()
            ##### Simpler only ReLU Done #####
            
            ## New ##
            frac = proj / (demp_flat.norm(dim=1) + 1e-30)    
            pen_total = (lam * torch.relu(proj)                              
                + lam * torch.relu(proj) * torch.relu(frac) / self.b_scale   
                ).sum()
            ## New ##

            loss = loss + pen_total / loss.numel()

        return loss