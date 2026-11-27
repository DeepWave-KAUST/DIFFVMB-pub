# genaib.py
# Author: Shijun Cheng (sjcheng.academic@gmail.com)
#
# Description:
#   Implementation of the GenAIB benchmark used in Part II of the manuscript,
#   following the formulation of Zhang et al. (2025), which builds on the
#   controllable velocity synthesis of Wang et al. (2024).
#
#   Differences from the depth-progressive framework (unet.py, datasets.py):
#     1. The full velocity model is generated in a single pass instead of
#        sequential depth windows (no shallow prior, no depth encodings).
#     2. The conditions (background velocity, migration image, and sparse
#        well column) are concatenated with the noisy velocity model along
#        the channel axis and fed to a standard U-Net, instead of being
#        injected through dedicated embedding branches in each residual block.
#     3. No unconditional training is used: all conditions are always present.
#
#   Following the Part II manuscript, the U-Net backbone has the same depth,
#   channel multipliers, attention resolutions, and timestep embedding as the
#   network of our method, so that the two networks have comparable capacity.
#   The original GenAIB network (one residual block per level, attention only
#   at the bottleneck, transposed-convolution upsampling) is therefore not
#   reproduced exactly; only its conditioning strategy is. The model reuses the diffusion process
#   (gaussian_diffusion.py) and the training loop (train_util.py) of our code.

import random
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from scipy.ndimage import gaussian_filter

from .nn import SiLU, conv_nd, linear, zero_module, normalization, checkpoint
from .fp16_util import convert_module_to_f16, convert_module_to_f32
from .unet import TimeEmbedding, Upsample, Downsample, AttentionBlock
from .datasets import (
    _list_image_files_recursively,
    normalizer_vel,
    normalizer_well_loc,
)
from .script_util import create_gaussian_diffusion


# ─── Network ──────────────────────────────────────────────────────────────────

class GenAIBResBlock(nn.Module):
    """
    Standard IDDPM residual block conditioned only on the timestep embedding.
    The physical conditions enter the network through the input concatenation.
    """
    def __init__(self, channels, time_emb_channels, dropout, out_channels=None,
                 use_scale_shift_norm=False, dims=2, use_checkpoint=False):
        super().__init__()
        self.out_channels = out_channels or channels
        self.use_scale_shift_norm = use_scale_shift_norm
        self.use_checkpoint = use_checkpoint
        self.in_layers = nn.Sequential(
            normalization(channels),
            SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )
        hidden = 2 * self.out_channels if use_scale_shift_norm else self.out_channels
        self.time_emb_layers = nn.Sequential(SiLU(), linear(time_emb_channels, hidden))
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            SiLU(),
            nn.Dropout(dropout),
            zero_module(conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)),
        )
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x, time_emb):
        return checkpoint(self._forward, (x, time_emb), self.parameters(), self.use_checkpoint)

    def _forward(self, x, time_emb):
        h = self.in_layers(x)
        te = self.time_emb_layers(time_emb).type(h.dtype)
        while te.dim() < h.dim():
            te = te[..., None]
        if self.use_scale_shift_norm:
            scale, shift = th.chunk(te, 2, dim=1)
            h = self.out_layers[0](h) * (1 + scale) + shift
            h = self.out_layers[1:](h)
        else:
            h = self.out_layers(h + te)
        return self.skip_connection(x) + h


class GenAIBSequential(nn.Sequential):
    """Sequential container passing the timestep embedding to residual blocks."""
    def forward(self, x, time_emb):
        for layer in self:
            x = layer(x, time_emb) if isinstance(layer, GenAIBResBlock) else layer(x)
        return x


class GenAIBUNet(nn.Module):
    """
    U-Net for the GenAIB benchmark. The input is the channel-wise concatenation
    of the noisy velocity model and the three conditions, in the order of
    Zhang et al. (2025, equation 14):
        [x_t, background (initial) velocity, well column, migration image].

    The forward signature matches UNetModel so that the same diffusion and
    training code can be used. The arguments cond_top and well_loc, which are
    specific to the depth-progressive framework, are ignored.
    """
    def __init__(
        self,
        model_channels=64,
        out_channels=1,
        num_res_blocks=2,
        attention_resolutions=(8, 16),
        dropout=0.0,
        channel_mult=(1, 2, 4, 8, 16),
        num_cond_channels=3,
        dims=2,
        use_checkpoint=False,
        num_heads=4,
        num_heads_upsample=-1,
        use_scale_shift_norm=True,
    ):
        super().__init__()
        if num_heads_upsample == -1:
            num_heads_upsample = num_heads
        self.padder_size = 2 ** len(channel_mult)

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            TimeEmbedding(model_channels),
            linear(model_channels, time_embed_dim),
            SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        # Input: noisy velocity (1 channel) + conditions (num_cond_channels)
        self.inp = conv_nd(dims, 1 + num_cond_channels, model_channels, 3, padding=1)

        # Encoder
        self.downs = nn.ModuleList([])
        encoder_channels = [model_channels]
        ch, ds = model_channels, 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [GenAIBResBlock(ch, time_embed_dim, dropout, out_channels=mult * model_channels,
                                         use_scale_shift_norm=use_scale_shift_norm, dims=dims,
                                         use_checkpoint=use_checkpoint)]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    layers.append(AttentionBlock(ch, use_checkpoint=use_checkpoint, num_heads=num_heads))
                self.downs.append(GenAIBSequential(*layers))
                encoder_channels.append(ch)
            if level != len(channel_mult) - 1:
                self.downs.append(GenAIBSequential(Downsample(ch, True, dims=dims)))
                encoder_channels.append(ch)
                ds *= 2

        # Bottleneck
        self.middle = GenAIBSequential(
            GenAIBResBlock(ch, time_embed_dim, dropout, use_scale_shift_norm=use_scale_shift_norm,
                           dims=dims, use_checkpoint=use_checkpoint),
            AttentionBlock(ch, use_checkpoint=use_checkpoint, num_heads=num_heads),
            GenAIBResBlock(ch, time_embed_dim, dropout, use_scale_shift_norm=use_scale_shift_norm,
                           dims=dims, use_checkpoint=use_checkpoint),
        )

        # Decoder
        self.ups = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                layers = [GenAIBResBlock(ch + encoder_channels.pop(), time_embed_dim, dropout,
                                         out_channels=model_channels * mult,
                                         use_scale_shift_norm=use_scale_shift_norm, dims=dims,
                                         use_checkpoint=use_checkpoint)]
                ch = model_channels * mult
                if ds in attention_resolutions:
                    layers.append(AttentionBlock(ch, use_checkpoint=use_checkpoint, num_heads=num_heads_upsample))
                if level and i == num_res_blocks:
                    layers.append(Upsample(ch, True, dims=dims))
                    ds //= 2
                self.ups.append(GenAIBSequential(*layers))

        self.out = nn.Sequential(
            normalization(ch),
            SiLU(),
            zero_module(conv_nd(dims, model_channels, out_channels, 3, padding=1)),
        )

    def convert_to_fp16(self):
        self.downs.apply(convert_module_to_f16)
        self.middle.apply(convert_module_to_f16)
        self.ups.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        self.downs.apply(convert_module_to_f32)
        self.middle.apply(convert_module_to_f32)
        self.ups.apply(convert_module_to_f32)

    @property
    def inner_dtype(self):
        return next(self.downs.parameters()).dtype

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        return F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode='replicate')

    def forward(self, inp, cond_top, inivp, ref, well, well_loc, timesteps, y=None):
        """
        :param inp:      noisy velocity model x_t, (N, 1, nz, nx)
        :param cond_top: ignored (shallow prior of the depth-progressive method)
        :param inivp:    background velocity, (N, 1, nz, nx)
        :param ref:      migration image, (N, 1, nz, nx)
        :param well:     sparse well column, (N, 1, nz, nx)
        :param well_loc: ignored (the well position is implicit in the well map)
        """
        if inivp is None or ref is None or well is None:
            raise ValueError("GenAIB is trained without unconditional training; "
                             "background velocity, migration image, and well must all be provided.")
        b, c, h, w = inp.shape
        x = th.cat([inp, inivp, well, ref], dim=1)
        x = self.check_image_size(x)

        time_emb = self.time_embed(timesteps)
        skips = []
        x = self.inp(x.type(self.inner_dtype))
        skips.append(x)
        for module in self.downs:
            x = module(x, time_emb)
            skips.append(x)
        x = self.middle(x, time_emb)
        for module in self.ups:
            x = module(th.cat([x, skips.pop()], dim=1), time_emb)
        x = self.out(x.type(inp.dtype))
        return x[:, :, :h, :w]


def genaib_model_and_diffusion_defaults():
    """Default hyperparameters, identical to those of our method where applicable."""
    return dict(
        num_channels=64,
        out_channels=1,
        channel_mult=(1, 2, 4, 8, 16),
        num_res_blocks=2,
        num_heads=4,
        num_heads_upsample=-1,
        attention_resolutions=(8, 16),
        dropout=0.0,
        learn_sigma=False,
        sigma_small=False,
        diffusion_steps=1000,
        noise_schedule="cosine",
        timestep_respacing="",
        use_kl=False,
        predict_xstart=True,
        rescale_timesteps=True,
        rescale_learned_sigmas=False,
        use_checkpoint=False,
        use_scale_shift_norm=True,
    )


def create_genaib_model_and_diffusion(
    num_channels, out_channels, channel_mult, num_res_blocks, num_heads, num_heads_upsample,
    attention_resolutions, dropout, learn_sigma, sigma_small, diffusion_steps, noise_schedule,
    timestep_respacing, use_kl, predict_xstart, rescale_timesteps, rescale_learned_sigmas,
    use_checkpoint, use_scale_shift_norm,
):
    """Instantiate the GenAIB U-Net and the same diffusion process as our method."""
    model = GenAIBUNet(
        model_channels=num_channels,
        out_channels=(out_channels if not learn_sigma else 2 * out_channels),
        num_res_blocks=num_res_blocks,
        attention_resolutions=attention_resolutions,
        dropout=dropout,
        channel_mult=channel_mult,
        use_checkpoint=use_checkpoint,
        num_heads=num_heads,
        num_heads_upsample=num_heads_upsample,
        use_scale_shift_norm=use_scale_shift_norm,
    )
    diffusion = create_gaussian_diffusion(
        steps=diffusion_steps,
        learn_sigma=learn_sigma,
        sigma_small=sigma_small,
        noise_schedule=noise_schedule,
        use_kl=use_kl,
        predict_xstart=predict_xstart,
        rescale_timesteps=rescale_timesteps,
        rescale_learned_sigmas=rescale_learned_sigmas,
        timestep_respacing=timestep_respacing,
    )
    return model, diffusion


# ─── Dataset ──────────────────────────────────────────────────────────────────

class GenAIBDataset(Dataset):
    """
    Full-model training samples for GenAIB, built from the same training files
    and with the same background smoothing and augmentation as our method.

    Returns a tuple with the same layout as BasicDataset so that TrainLoop can
    be reused: (vp, cond_top, inivp, struc, well, well_loc, out_dict), where
    cond_top is a dummy tensor that is ignored by GenAIBUNet.
    """
    def __init__(self, data_dir, vmax, vmin):
        super().__init__()
        self.files = _list_image_files_recursively(data_dir)
        self.vmax = vmax
        self.vmin = vmin

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        vp = data['vp']
        struc = data['mig']
        # Background velocity with randomized smoothing, as for our method
        inivp = gaussian_filter(vp.copy(), sigma=random.randint(18, 22))
        nz, nx = vp.shape

        # Random lateral flip
        if random.uniform(0, 1) >= 0.5:
            vp, inivp, struc = np.fliplr(vp), np.fliplr(inivp), np.fliplr(struc)

        vp = normalizer_vel(vp, dmin=self.vmin, dmax=self.vmax)
        inivp = normalizer_vel(inivp, dmin=self.vmin, dmax=self.vmax)

        # Single well at a random lateral position over the full depth
        well_loc = random.randint(0, nx - 1)
        well = np.zeros_like(vp)
        well[:, well_loc] = vp[:, well_loc]
        well_loc = np.array([normalizer_well_loc(well_loc, dmax=nx)], dtype=np.float32)

        to_tensor = lambda a: np.expand_dims(np.array(a, dtype=np.float32), axis=0)
        cond_top = np.zeros((1, 1, 1), dtype=np.float32)   # unused by GenAIB
        return to_tensor(vp), cond_top, to_tensor(inivp), to_tensor(struc), to_tensor(well), well_loc, {}


def load_genaib_data(*, data_dir, batch_size, vmax, vmin, deterministic=False):
    """Infinite generator over GenAIB training batches."""
    if not data_dir:
        raise ValueError("unspecified data directory")
    loader = DataLoader(
        GenAIBDataset(data_dir, vmax, vmin),
        batch_size=batch_size,
        shuffle=not deterministic,
        num_workers=4,
        drop_last=True,
    )
    while True:
        yield from loader
