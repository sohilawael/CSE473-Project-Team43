
Author: Sohila Wael
Date: 2026-12-03

Default (R1): latent 64, β = 1, KL warm-up on.

- R2 (latent 32): higher reconstruction error (blurrier), because there is less room to store image details. Most of the 32 units will be active, because every unit is needed.
- R3 (latent 128): reconstruction error about the same as R1, because 64 units are already enough. Many more inactive units, because the images do not need 128 numbers and KL collapses the unused ones.
- R4 (β = 0.5): lower reconstruction error (sharper), higher KL and more active units, because weaker KL lets the posteriors become narrower and more spread out.
- R5 (β = 4): highest reconstruction error (blurriest) and the fewest active units, because strong KL pushes posteriors towards the prior and causes posterior collapse.
- R6 (warm-up off): fewer active units than R1, because KL penalises the latent units before the decoder has learned to use them, so some collapse early.

Expected overlap in latent space: Bedlington terrier and Border terrier (two dog breeds with similar shape, fur and backgrounds), and coucal and limpkin (two birds in natural backgrounds).

At 10% of the TRAIN labels (1,166 images, same subset for all), with three seeds:

- Linear probe: smallest drop from its 100% score, because it learns only 650 parameters on frozen VAE features, and 1,166 examples are enough for that. Its level stays low (about 0.35 macro-F1 at 100%).
- Supervised baseline: largest drop, because it must learn about 1.3M parameters from random initialisation with only 1,166 labelled images, so it overfits.
- Fine-tuned encoder: drops less than the baseline and beats it at 10%, because it starts from the VAE encoder, which already learned from all TRAIN images without labels. At 100% the two were tied, so pretraining should help mainly when labels are scarce.

## Milestone 2 – Step 3 (Generation) – Sohila Wael
- Prior N(0, I) samples: blurry but image-like, because the KL term pulled the codes toward N(0, I), but only partly.
- Fitted-Gaussian samples will look more realistic than N(0, I) samples and have a lower FID,
  because they are drawn around the real TRAIN codes, the region the decoder learned.
- Class-conditional samples will mostly capture the colour and background of each class rather than
  the object's shape, since in Milestone 1 the VAE organised images by brightness, colour and background.

## Milestone 2 – Step 4 (VAE-GAN) – Sohila Wael
- VAE-GAN samples will be sharper than VAE samples, because the discriminator pushes the decoder towards realistic images.
- VAE-GAN FID will be lower than the VAE's (228.8), because the generated images will be closer to real images.
- Reconstruction MSE on VAL will go down compared with the VAE (0.0181).

### Step 4 – run 3 decision rule (written before the run) – Sohila Wael
Run 3 changes one thing vs run 2: the discriminator judges reconstructions only (slide 29).
It is accepted as the final VAE-GAN if, at the last epoch (40): prior samples are not black,
and FID_2048 <= 236 (R1 VAE on the same scale). Otherwise training stops, the run with the
lowest final FID_2048 is reported, and the negative result is explained.
