# train_genaib.py
# Author: Shijun Cheng (sjcheng.academic@gmail.com)
#
# Description:
#   Training script for the GenAIB benchmark used in Part II of the manuscript
#   (Zhang et al., 2025). The network generates the full velocity model in a
#   single pass, with the background velocity, migration image, and sparse well
#   column concatenated with the noisy velocity model at the input. No
#   unconditional training is used, so all condition-dropping probabilities
#   are set to zero.
#
#   The same training data, diffusion process, optimizer, learning rate, EMA
#   rate, and number of iterations as our method are used. Because the full
#   model is processed at once, the batch size is reduced to 8.
#
# Usage:
#   python train_genaib.py [--data_dir PATH] [--batch_size N] ...

import argparse
import os
import torch as th

from code import logger
from code.genaib import (
    genaib_model_and_diffusion_defaults,
    create_genaib_model_and_diffusion,
    load_genaib_data,
)
from code.resample import create_named_schedule_sampler
from code.script_util import args_to_dict, add_dict_to_argparser
from code.train_util import TrainLoop


def main():
    args = create_argparser().parse_args()
    logger.configure()

    device = th.device('cuda') if th.cuda.is_available() else th.device('cpu')
    logger.log(f"Using device: {device}")

    logger.log("Creating GenAIB model and diffusion process...")
    params = args_to_dict(args, genaib_model_and_diffusion_defaults().keys())
    model, diffusion = create_genaib_model_and_diffusion(**params)
    model.to(device)

    os.makedirs(args.dir_cp, exist_ok=True)
    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    logger.log("Setting up data loader...")
    data = load_genaib_data(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        vmax=args.vmax,
        vmin=args.vmin,
    )

    logger.log("Starting training loop...")
    TrainLoop(
        model=model,
        diffusion=diffusion,
        data=data,
        batch_size=args.batch_size,
        lr=args.lr,
        ema_rate=args.ema_rate,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        resume_checkpoint=args.resume_checkpoint,
        dir_cp=args.dir_cp,
        use_fp16=args.use_fp16,
        fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler,
        weight_decay=args.weight_decay,
        lr_anneal_steps=args.lr_anneal_steps,
        inivpcond_drop=0.0,     # no unconditional training in GenAIB
        wellcond_drop=0.0,
        refcond_drop=0.0,
    ).run_loop()


def create_argparser():
    defaults = dict(
        data_dir="../dataset/part2/train/",   # same training data as our method
        schedule_sampler="uniform",
        lr=1e-4,
        weight_decay=0.0,
        lr_anneal_steps=0,                    # fixed learning rate, as for our method (stop after 100000 iterations)
        batch_size=8,                         # reduced because the full model is processed at once
        ema_rate="0.999",
        log_interval=100,
        save_interval=10000,
        resume_checkpoint="",
        dir_cp='./checkpoints_genaib/',
        use_fp16=False,
        fp16_scale_growth=1e-3,
        vmax=4500,
        vmin=1500,
    )
    defaults.update(genaib_model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
