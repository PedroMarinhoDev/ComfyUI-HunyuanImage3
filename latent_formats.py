"""The latent format for HunyuanImage-3.0's hunyuan-image-vae-v1.

Upstream ComfyUI gained an identical class in `comfy/latent_formats.py` for the in-repo port; this
package carries its own so it runs against stock ComfyUI. The two are interchangeable, and the model
node hands this one to the sampler through the model's own config.

32 latent channels, spatial /16, temporal /4. The reference pipeline divides the transformer's latent
by this factor before its VAE and multiplies its encode by it, i.e. `model latent = vae latent *
scale_factor` — which is exactly what LatentFormat expresses, and it is applied at the sampler
boundary through `process_in`/`process_out` rather than inside the VAE (`comfy/sd.py` keeps every
VAE unscaled, so folding it in here would double-divide a LATENT arriving from elsewhere).

`latent_rgb_factors` and `latent_rgb_factors_bias` were fitted via ridge regression against
`hunyuan_image_3_vae_fp16.safetensors` in model-latent space (`vae.encode(img) * scale_factor`),
so ComfyUI's `KSampler` displays live previews (held-out R^2 = 0.982).
"""

import comfy.latent_formats


class HunyuanImage3(comfy.latent_formats.LatentFormat):
    latent_channels = 32
    latent_dimensions = 3
    spacial_downscale_ratio = 16
    temporal_downscale_ratio = 4
    scale_factor = 0.562679178327931
    latent_rgb_factors = [
        [-0.0194, -0.0052, -0.0313],
        [ 0.0302,  0.0202, -0.0311],
        [-0.0578,  0.0413, -0.0114],
        [-0.0202,  0.0193, -0.0120],
        [-0.0239, -0.0520, -0.0512],
        [ 0.0147, -0.0138, -0.0190],
        [-0.0247,  0.0068, -0.0027],
        [ 0.0015, -0.0194, -0.0132],
        [-0.0090, -0.0434, -0.0039],
        [ 0.0376,  0.0287, -0.0565],
        [-0.0614,  0.0397, -0.0159],
        [-0.0466,  0.0152, -0.0172],
        [-0.0354, -0.0085, -0.0451],
        [ 0.0395,  0.0269, -0.0317],
        [-0.0347,  0.0309, -0.0263],
        [ 0.0055, -0.0113, -0.0004],
        [-0.0606, -0.0226, -0.0433],
        [ 0.0482,  0.0539, -0.0613],
        [-0.0566,  0.0489, -0.0163],
        [-0.0029,  0.0023, -0.0129],
        [-0.0167, -0.0768, -0.0392],
        [ 0.0052,  0.0038, -0.0024],
        [-0.0139, -0.0011, -0.0067],
        [-0.0008,  0.0179, -0.0155],
        [-0.0396, -0.0701, -0.0267],
        [ 0.0537,  0.0010, -0.0321],
        [-0.0445,  0.0417, -0.0065],
        [-0.0059, -0.0137,  0.0245],
        [-0.0426, -0.0207, -0.0625],
        [ 0.0110,  0.0241, -0.0382],
        [-0.0224,  0.0055, -0.0145],
        [ 0.0059,  0.0074,  0.0032],
    ]
    latent_rgb_factors_bias = [0.0654, 0.0356, -0.0220]
