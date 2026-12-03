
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
