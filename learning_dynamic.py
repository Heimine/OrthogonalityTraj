# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""
Trajectory (a,b,r) calculation over EDM training checkpoints.

Corners of the triangle at fixed sigma:
  p0  = earliest available snapshot in the run dir (ideally the init snapshot)
  fB  = released/reference EDM network trained on full data  (Bayes proxy)
  f*  = closed-form empirical-optimal denoiser over the subset training images:
        f*(x) = sum_j softmax_j(-||x - x_j||^2 / (2 sigma^2)) x_j
        (exact minimizer of the denoising loss under the empirical distribution)

For every checkpoint t:  p_t = D_theta_t(probe_noisy, sigma), then project
h_t = p_t - p0 onto span{s, r} to get (a_t, b_t), and q_frac = ||q_t||^2/||h_t||^2.

Run from inside the EDM repo root, e.g.:

  python learning_dynamic.py \
      --run-dir training-runs/00000-cifar10-32x32-uncond-ddpmpp-edm-gpus2-batch512-fp32 \
      --data-zip datasets/cifar10-32x32.zip \
      --ref-pkl https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-cifar10-32x32-uncond-vp.pkl \
      --sigma 0.3 --n-probe=2048 --size-num=2048 \
      --n-heldout=2048 \
      --out=learning_dynamic/trajectory_cifar10_sigma_p3.npz
"""

import argparse, glob, os, pickle, re, zipfile, io, json
import numpy as np
import torch
import dnnlib

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def find_snapshots(run_dir):
    """Return [(step_int, path)] sorted by step."""
    paths = glob.glob(os.path.join(run_dir, 'network-snapshot-*.pkl'))
    out = []
    for p in paths:
        m = re.search(r'network-snapshot-(\d+)\.pkl$', p)
        if m:
            out.append((int(m.group(1)), p))
    out.sort(key=lambda x: x[0])
    if not out:
        raise FileNotFoundError(f'no network-snapshot-*.pkl found in {run_dir}')
    return out


def load_net(pkl_path, device):
    """Load an EDM snapshot (local path or URL) and return the EMA net in eval mode."""
    with dnnlib.util.open_url(pkl_path) as f:
        data = pickle.load(f)
    print(data.keys())
    net = data['ema'].to(device).eval()
    return net


def load_images_from_zip(zip_path, n_max=None):
    """Load images from an EDM dataset zip -> float tensor in [-1, 1], NCHW.

    EDM dataset zips contain png files (+ dataset.json). We read them directly
    to avoid depending on the training_set class configuration.

    n_max truncates the (sorted) file list BEFORE decoding. This matters for
    large zips: full ImageNet-64 is ~1.28M pngs, which is ~16 GB as uint8 and
    ~63 GB once cast to float32, with both alive at once during the cast. That
    is a host-RAM OOM (cgroup oom-kill), not a GPU one. Only read what the
    caller actually needs.
    """
    import PIL.Image
    imgs = []
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith('.png'))
        print(f'{len(names)} pngs in {zip_path}')
        if n_max is not None:
            names = names[:n_max]
        print(f'decoding {len(names)}')
        for name in names:
            with z.open(name) as f:
                img = PIL.Image.open(io.BytesIO(f.read())).convert('RGB')
            imgs.append(np.asarray(img, dtype=np.uint8))
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float()  # N,C,H,W in [0,255]
    x = x / 127.5 - 1.0                                               # -> [-1, 1] (EDM convention)
    print(torch.min(x), torch.max(x))
    return x


@torch.no_grad()
def denoise(net, x_noisy, sigma, batch=128):
    """EDM preconditioned denoiser D(x; sigma), batched. x_noisy: (P,C,H,W)."""
    outs = []
    sig = torch.as_tensor(sigma, dtype=torch.float32, device=x_noisy.device)
    for i in range(0, x_noisy.shape[0], batch):
        xb = x_noisy[i:i + batch]
        outs.append(net(xb, sig.expand(xb.shape[0])).float())
    return torch.cat(outs)


@torch.no_grad()
def empirical_denoiser(x_noisy, train_flat, sigma, chunk=64):
    """Closed-form f*(x) = softmax_j(-||x - x_j||^2 / 2 sigma^2) @ x_j.

    x_noisy: (P,C,H,W); train_flat: (N, D) with D = C*H*W. Returns (P,C,H,W)
    and the own-point weight diagnostics are computed by the caller.
    Log-sum-exp stabilized.
    """
    P = x_noisy.shape[0]
    shape = x_noisy.shape[1:]
    xf = x_noisy.reshape(P, -1)                                   # (P, D)
    outs, all_logw = [], []
    for i in range(0, P, chunk):
        xb = xf[i:i + chunk]                                      # (p, D)
        d2 = torch.cdist(xb, train_flat) ** 2                     # (p, N)
        logw = -d2 / (2 * sigma ** 2)
        logw = logw - logw.max(dim=1, keepdim=True).values        # stabilize
        w = torch.softmax(logw, dim=1)                            # (p, N)
        outs.append(w @ train_flat)                               # (p, D)
        all_logw.append(w)
    fstar = torch.cat(outs).reshape(P, *shape)
    weights = torch.cat(all_logw)                                 # (P, N) softmax weights
    return fstar, weights


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True, help='training run dir containing network-snapshot-*.pkl')
    ap.add_argument('--data-zip', required=True, help='the 2048-image dataset zip used for training')
    ap.add_argument('--ref-pkl', required=True, help='reference (full-data) EDM pickle: local path or URL -> f_B proxy')
    ap.add_argument('--sigma', type=float, default=0.5, help='probe noise level')
    ap.add_argument('--n-probe', type=int, default=512, help='number of probe images (subset of training set)')
    ap.add_argument('--n-heldout', type=int, default=0)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--seed', type=int, default=999)
    ap.add_argument('--out', default='triangle_results.npz')
    ap.add_argument('--size-num', type=int, default=4096)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    # ---- training images (all N needed for f*) -------------------------------
    n_need = args.size_num + args.n_heldout
    x_all = load_images_from_zip(args.data_zip, n_max=n_need).to(device)  # (N,C,H,W) in [-1,1]
    N = x_all.shape[0]
    x_train = x_all[:args.size_num]
    N_train = x_train.shape[0]
    x_test = x_all[args.size_num:int(args.size_num + args.n_heldout)]
    print(f"Number of images {N}, number of training: {N_train}, number of test: {x_test.shape[0]}")
    train_flat = x_train.reshape(N_train, -1)                               # (N, D)
    print(f'loaded {N} training images, D = {train_flat.shape[1]}')

    # ---- frozen probe set -----------------------------------------------------
    g = torch.Generator(device='cpu').manual_seed(args.seed)
    probe_idx = torch.randperm(N_train, generator=g)[:args.n_probe]
    probe_clean = x_train[probe_idx]
    probe_eps = torch.randn(probe_clean.shape, generator=g).to(device)  # frozen forever
    probe_noisy = probe_clean + args.sigma * probe_eps
    print(f'probe: {args.n_probe} renoised training images at sigma = {args.sigma}')

    # ---- f*: closed-form empirical denoiser + own-weight sanity check --------
    fstar, W = empirical_denoiser(probe_noisy, train_flat, args.sigma)
    own_w = W[torch.arange(args.n_probe), probe_idx.to(device)]
    frac_sharp = (own_w > 0.99).float().mean().item()
    print(f'own-point softmax weight: median {own_w.median():.4f}, '
          f'fraction > 0.99: {frac_sharp:.3f}')
    if frac_sharp < 0.9:
        print('WARNING: f* is not in the sharp (memorization) regime at this sigma; '
              'r loses its clean Bayes-residual interpretation. Consider smaller sigma.')

    # ---- f_B proxy: reference full-data EDM ----------------------------------
    ref_net = load_net(args.ref_pkl, device)
    fB = denoise(ref_net, probe_noisy, args.sigma, args.batch)
    del ref_net

    # ---- p0: earliest snapshot -------------------------------------------------
    snaps = find_snapshots(args.run_dir)
    steps = [s for s, _ in snaps]
    print(f'found {len(snaps)} snapshots, steps {steps[0]} .. {steps[-1]}')
    if steps[0] != 0:
        print(f'WARNING: earliest snapshot is {steps[0]}, not 0 -> p0 is not the true init; '
              f'early trajectory (and s = fB - p0) will be measured from there.')
    p0_net = load_net(snaps[0][1], device)
    p0 = denoise(p0_net, probe_noisy, args.sigma, args.batch)
    del p0_net

    # ---- frame ----------------------------------------------------------------
    s = (fB - p0).flatten().double()
    r = (fstar - fB).flatten().double()
    ss, rr, sr = (s @ s).item(), (r @ r).item(), (s @ r).item()
    cos_sr = sr / (ss * rr) ** 0.5
    print(f'||s|| = {ss**0.5:.4f}  ||r|| = {rr**0.5:.4f}  cos(s,r) = {cos_sr:.4f}')
    Bmat = torch.tensor([[ss, sr], [sr, rr]], dtype=torch.float64)
    Binv = torch.linalg.inv(Bmat)

    # ---- optional held-out probes for e_B(t) ----------------------------------
    heldout_noisy, fB_held = None, None
    if args.n_heldout > 0:
        # x_held = load_images_from_zip(args.heldout_zip)[:args.n_heldout].to(device)
        x_held = x_test
        held_eps = torch.randn(x_held.shape, generator=g).to(device)
        heldout_noisy = x_held + args.sigma * held_eps
        heldout_clean = x_held
        ref_net = load_net(args.ref_pkl, device)
        fB_held = denoise(ref_net, heldout_noisy, args.sigma, args.batch)
        del ref_net
        print(f'held-out panel: {x_held.shape[0]} images')

    # ---- sweep -----------------------------------------------------------------
    log = {'step': [], 'a': [], 'b': [], 'q_frac': [], 'h_norm': [],
           'dist_fB': [], 'dist_fstar': [], 'eB_heldout': [], 'mse_test': []}

    for step, path in snaps:
        net = load_net(path, device)
        pt = denoise(net, probe_noisy, args.sigma, args.batch)

        h = (pt - p0).flatten().double()
        rhs = torch.tensor([(h @ s).item(), (h @ r).item()], dtype=torch.float64)
        a, b = (Binv @ rhs).tolist()
        h2 = (h @ h).item()
        proj2 = a * a * ss + 2 * a * b * sr + b * b * rr
        q_frac = max(h2 - proj2, 0.0) / h2 if h2 > 0 else 0.0

        log['step'].append(step)
        log['a'].append(a); log['b'].append(b)
        log['q_frac'].append(q_frac); log['h_norm'].append(h2 ** 0.5)
        log['dist_fB'].append(((pt - fB) ** 2).mean().item())
        log['dist_fstar'].append(((pt - fstar) ** 2).mean().item())

        if heldout_noisy is not None:
            pt_h = denoise(net, heldout_noisy, args.sigma, args.batch)
            log['eB_heldout'].append(((pt_h - fB_held) ** 2).mean().item())
            log['mse_test'].append(((pt_h - heldout_clean) ** 2).mean().item()) 
        else:
            log['eB_heldout'].append(float('nan'))
            log['mse_test'].append(float('nan')) 

        del net
        print(f'step {step:>8d}: a={a:+.3f}  b={b:+.3f}  q_frac={q_frac:.3f}  '
              f'|p-fB|^2={log["dist_fB"][-1]:.5f}  |p-f*|^2={log["dist_fstar"][-1]:.5f}')

    mse_test_arr = np.array(log['mse_test'])
    if np.isnan(mse_test_arr).all():
        best_i, best_step = None, None
        print('no held-out test loss (n_heldout=0) -> no min-test-loss marker')
    else:
        best_i = int(np.nanargmin(mse_test_arr))
        best_step = log['step'][best_i]
        print(f'min test MSE {mse_test_arr[best_i]:.5f} at step {best_step}')
        
    meta = dict(sigma=args.sigma, n_probe=args.n_probe, n_train=N_train,
            cos_sr=cos_sr, s_norm=ss ** 0.5, r_norm=rr ** 0.5,
            own_weight_median=own_w.median().item(), frac_sharp=frac_sharp,
            p0_step=steps[0], ref_pkl=args.ref_pkl)
    np.savez(args.out, **{k: np.array(v) for k, v in log.items()}, meta=json.dumps(meta))
    print(f'saved -> {args.out}')

    # ---- plot ------------------------------------------------------------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(21, 5))
    st = log['step']

    ax = axes[0]
    sc = ax.scatter(log['a'], log['b'], c=st, cmap='viridis', s=18)
    ax.plot(log['a'], log['b'], '-', color='gray', alpha=0.4, lw=1)
    ax.plot([0, 1], [0, 1], '--', color='black', alpha=0.5, label='direct chord')
    ax.scatter([0, 1, 1], [0, 0, 1], c='red', zorder=5, s=40)
    if best_i is not None:
        ax.scatter(log['a'][best_i], log['b'][best_i], marker='*', s=320,
                   facecolor='gold', edgecolor='black', zorder=6, label='min test loss')
    ax.annotate('$p_0$', (0, 0), textcoords='offset points', xytext=(6, -10))
    ax.annotate('$\\hat f_B$ (ref EDM)', (1, 0), textcoords='offset points', xytext=(-75, 8))
    ax.annotate('$f^*$ (empirical)', (1, 1), textcoords='offset points', xytext=(-70, 6))
    ax.set_xlabel('a'); ax.set_ylabel('b')
    ax.set_title(f'triangle, sigma={args.sigma}, cos(s,r)={cos_sr:.3f}')
    ax.legend(loc='lower right'); fig.colorbar(sc, ax=ax, label='snapshot step')

    axes[1].plot(st, log['a'], label='a'); axes[1].plot(st, log['b'], label='b')
    axes[1].set_xlabel('step'); axes[1].set_title('coordinates'); axes[1].legend()
    if best_i is not None:
        axes[1].axvline(best_step, color='gold', ls=':', lw=1.2, zorder=0)
        axes[1].scatter([best_step], [log['a'][best_i]], marker='*', s=220,
                        facecolor='gold', edgecolor='black', zorder=6)
        axes[1].scatter([best_step], [log['b'][best_i]], marker='*', s=220,
                        facecolor='gold', edgecolor='black', zorder=6, label='min test loss')

    axes[2].plot(st, log['dist_fB'], label='$\\|p_t-\\hat f_B\\|^2$')
    axes[2].plot(st, log['dist_fstar'], label='$\\|p_t-f^*\\|^2$')
    if not np.isnan(log['mse_test']).all():
        axes[2].plot(st, log['mse_test'], label='test MSE (vs clean)', ls=':')
    if not np.isnan(log['eB_heldout']).all():
        axes[2].plot(st, log['eB_heldout'], label='held-out $e_B$', ls='--')
    axes[2].set_xlabel('step'); axes[2].set_title('distances (probe MSE)'); axes[2].legend()
    if best_i is not None:
        axes[2].axvline(best_step, color='gold', ls=':', lw=1.2, zorder=0)
        for key in ['dist_fB', 'dist_fstar', 'mse_test', 'eB_heldout']:
            y = log[key][best_i]
            if not np.isnan(y):
                axes[2].scatter([best_step], [y], marker='*', s=200,
                                facecolor='gold', edgecolor='black', zorder=6)

    axes[3].plot(st, log['q_frac'], color='tab:red')
    axes[3].set_xlabel('step'); axes[3].set_ylim(0, 1)
    axes[3].set_title('$\\|q_t\\|^2/\\|h_t\\|^2$ (out-of-plane fraction)')
    if best_i is not None:
        axes[3].axvline(best_step, color='gold', ls=':', lw=1.2, zorder=0)
        axes[3].scatter([best_step], [log['q_frac'][best_i]], marker='*', s=220,
                        facecolor='gold', edgecolor='black', zorder=6)

    plt.tight_layout()
    png = os.path.splitext(args.out)[0] + '.png'
    plt.savefig(png, dpi=130)
    print(f'plot -> {png}')


if __name__ == '__main__':
    main()