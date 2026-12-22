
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

## Milestone 2 – Step 1 (Three From-Scratch Classifiers) – Youssef Ahmed
- Expected Winner (by VAL macro-F1 at 100% labels): **ResNet-64** (followed by Efficient Network MBConv, with Small ViT trailing on 11,662 training images).
- Reasoning:
  1. Strong convolutional inductive bias on 64×64 RGB images under fixed Milestone 1 augmentation (`flip + 4 px reflect pad + random 64×64 crop`), whereas a ViT trained from scratch lacks locality priors on 11.6k images.
  2. ResNet-64 (~2.80M parameters, 18 weighted layers with skip connections and a 3×3 stride-1 stem preserving full 64×64 resolution in Stage 1) provides higher capacity than the M1 supervised baseline (953k params, VAL F1 = 0.7144) while optimizing cleanly within 6,000 steps.
  3. Expected to clearly beat both M1 baselines while remaining below the ImageNet-1k pretrained ResNet-18 reference (TEST F1 = 0.9416).

## Milestone 2 – Step 2 (Five Optimisers Study on ResNet-64) – Youssef Ahmed
- Expected Winner (by VAL accuracy & macro-F1): **AdamW** (at `lr = 1e-3` or `3.16e-3`), followed closely by **NAdam** and **SGD + Nesterov**, with **Adam** slightly behind AdamW and **RMSprop** trailing or showing higher LR sensitivity.
- Reasoning:
  1. Under PyTorch library defaults, AdamW is the only optimiser with built-in decoupled regularisation (`weight_decay = 0.01`), expected to curb overfitting on 2.8M params / 11.6k images.
  2. Adaptive first+second moment optimisers (NAdam, Adam, AdamW) should reach 90% of their peak VAL accuracy in fewer steps than SGD + Nesterov.
  3. RMSprop (default `momentum = 0.0`) lacks first-moment smoothing and should show narrower LR stability.

## Milestone 2 – Step 5 (Usefulness of Generated Images at 10% Labels) – Youssef Ahmed
- Generator Chosen (Brief Slide 36): **VAE R1** (lower FID: `235.29` vs. VAE-GAN `246.19`).
- Classifier & Optimiser: **ResNet-64** + **SGD + Nesterov** (`lr = 3.16e-2`, `momentum = 0.9`, `cosine`).
- Expected Outcome (Ratio 1 vs. Ratio 0 across 3 seeds): **Ratio 1 (real + generated) is expected to slightly hurt or tie with Ratio 0 (real only)** on VAL macro-F1.
- Reasoning:
  1. High VAE FID (`235.29`) and blurry outputs that capture colour/background more than sharp object structure.
  2. Fitting per-class diagonal-covariance Gaussians on only ~117 labelled codes per class (Slide 37) limits synthetic diversity and introduces distribution mismatch.
  3. Mixing 50% blurry synthetic images into 10% real data is more likely to inject label noise than useful novel intra-class variation.
