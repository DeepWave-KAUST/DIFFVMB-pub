# sample_genaib.py
# Author: Shijun Cheng (sjcheng.academic@gmail.com)
#
# Description:
#   Sampling script for the GenAIB benchmark used in Part II of the manuscript
#   (Zhang et al., 2025). The full velocity model is generated in a single
#   pass, conditioned on the background velocity, the migration image, and a
#   single well. The test models, background smoothing, and well position are
#   the same as in sample.py for our method, so the outputs can be compared
#   directly.
#
# Usage:
#   python sample_genaib.py --model_path PATH --timestep_respacing ddim10
#   python sample_genaib.py --model_path PATH --one_step True
#   The first command uses DDIM sampling with the same number of steps as our
#   method; the second uses the one-step sampling of Zhang et al. (2025,
#   equation 16). Use --sub_batch_size to generate the ensemble in smaller
#   chunks if the GPU memory is limited.

import argparse
import os
import numpy as np
import torch as th
import scipy.io as sio
from scipy.ndimage import gaussian_filter

from code import logger
from code.datasets import normalizer_vel, denormalizer_vel, normalizer_well_loc
from code.genaib import genaib_model_and_diffusion_defaults, create_genaib_model_and_diffusion
from code.script_util import add_dict_to_argparser, args_to_dict


def main():
    args = create_argparser().parse_args()
    device = th.device('cuda') if th.cuda.is_available() else th.device('cpu')
    logger.configure()

    # ── Model and diffusion setup ──────────────────────────────────────────────
    logger.log("creating GenAIB model and diffusion...")
    params = args_to_dict(args, genaib_model_and_diffusion_defaults().keys())
    model, diffusion = create_genaib_model_and_diffusion(**params)
    model.load_state_dict(th.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()

    sample_fn = diffusion.ddim_sample_loop if args.use_ddim else diffusion.p_sample_loop
    dir_output = f'./output_genaib/{args.timestep_respacing}/' if args.use_ddim else './output_genaib/ddpm/'
    os.makedirs(dir_output, exist_ok=True)

    for md in ['Syn', 'Marmousi']:
        print(f'GenAIB sampling for model {md} with batch size {args.batch_size}')

        # ── Load test data (same settings as sample.py) ───────────────────────
        dict_ = sio.loadmat(f'../dataset/part2/test/{md}.mat')
        vp = dict_['vp']
        mig = dict_['mig']
        inivp = gaussian_filter(vp.copy(), sigma=20)   # background velocity
        nz, nx = vp.shape

        vp_n = normalizer_vel(vp, dmin=args.vmin, dmax=args.vmax)
        inivp_n = normalizer_vel(inivp, dmin=args.vmin, dmax=args.vmax)

        # Single well over the full depth at the same position as in sample.py
        well_loc_index = args.well_loc_index
        well_n = np.zeros_like(vp_n)
        well_n[:, well_loc_index] = vp_n[:, well_loc_index]
        well_loc = np.array([normalizer_well_loc(well_loc_index, dmax=nx)], dtype=np.float32)

        to_t = lambda a: th.tensor(np.ascontiguousarray(a), dtype=th.float32)[None, None].to(device)
        vp_t, inivp_t, mig_t, well_t = to_t(vp_n), to_t(inivp_n), to_t(mig), to_t(well_n)

        # ── Generate the ensemble, optionally in chunks ───────────────────────
        samples = []
        n_done = 0
        while n_done < args.batch_size:
            nb = min(args.sub_batch_size, args.batch_size - n_done)
            cond = (
                inivp_t.repeat(nb, 1, 1, 1),
                mig_t.repeat(nb, 1, 1, 1),
                well_t.repeat(nb, 1, 1, 1),
                th.tensor(well_loc, device=device).repeat(nb, 1),
            )
            if args.one_step:
                # One-step sampling of Zhang et al. (2025, equation 16): the
                # x0-predicting network is applied once to Gaussian noise.
                noise = th.randn(nb, args.out_channels, nz, nx, device=device)
                t = th.full((nb,), args.one_step_t, device=device, dtype=th.long)
                with th.no_grad():
                    out = diffusion.p_mean_variance(model, noise, None, *cond, t,
                                                    clip_denoised=args.clip_denoised)
                sample = out["pred_xstart"]
            else:
                sample, _, _, _, _ = sample_fn(
                    model,
                    None,                               # no shallow prior in GenAIB
                    *cond,
                    well_loc_index,
                    (nb, args.out_channels, nz, nx),
                    scale_factor=None,                  # no well guidance in GenAIB
                    clip_denoised=args.clip_denoised,
                )
            samples.append(denormalizer_vel(sample, dmin=args.vmin, dmax=args.vmax).squeeze(1))
            n_done += nb
        samples = th.cat(samples, dim=0)                # (B, nz, nx), physical units

        pred_mean = samples.mean(dim=0)
        pred_std = samples.std(dim=0)
        mae = th.mean(th.abs(pred_mean - th.tensor(vp, dtype=th.float32, device=device))).item()
        print(f'{md}: MAE of the ensemble mean = {mae:.2f} m/s')

        sio.savemat(
            f'{dir_output}{md}_genaib_batch{args.batch_size}_out.mat',
            {
                'pred_mean': pred_mean.cpu().numpy(),
                'pred_std': pred_std.cpu().numpy(),
                'sample': samples.cpu().numpy(),
                'accs': mae,
            },
        )

    logger.log("sampling complete")


def create_argparser():
    defaults = dict(
        clip_denoised=True,
        use_ddim=True,
        one_step=False,                         # one-step sampling of Zhang et al. (2025, equation 16)
        one_step_t=0,                           # timestep index used for one-step sampling (equation 16 uses t = 0)
        batch_size=50,                          # number of realizations
        sub_batch_size=50,                      # realizations generated per forward pass
        model_path="../trained_model/model_genaib.pt",
        well_loc_index=100,                     # same well position as in sample.py
        vmax=4500,
        vmin=1500,
    )
    defaults.update(genaib_model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
