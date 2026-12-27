# CSE473 Computational Intelligence — Team T43

**Learning ImageNet Representations with Variational Autoencoders and GANs**
Ain Shams University · Faculty of Engineering · Mechatronics Engineering Department · Fall 2026

## Overview

This project studies how much a neural network can learn from images **without labels**, and what that knowledge is good for. Our team trains a convolutional variational autoencoder (VAE) from scratch on its own ten-class subset of ImageNet-1k (ILSVRC-2012). We then use the learned representation for classification, and the learned decoder for image generation, and compare both against supervised and adversarial alternatives.

The work is split into two milestones that share the same dataset and the same data splits.

| | Milestone 1: Encoder and classification | Milestone 2: Classifiers, generation and GANs |
|---|---|---|
| Question | Is an unsupervised VAE encoder a good starting point for classification? | How do stronger classifiers and optimisers compare, and can generated images help? |
| Focus | Representation learning, latent-space analysis, label efficiency | Advanced classifiers, optimisers, generation, VAE-GAN, synthetic training data |

## Dataset

Team T43 works with ten ImageNet-1k classes. No other team shares any of them, so every result comes from our own experiments.

| Label | WordNet ID | Class |
|---|---|---|
| 0 | n01498041 | stingray |
| 1 | n01824575 | coucal |
| 2 | n02013706 | limpkin |
| 3 | n02093647 | Bedlington terrier |
| 4 | n02093754 | Border terrier |
| 5 | n02927161 | butcher shop |
| 6 | n03394916 | French horn |
| 7 | n04116512 | rubber eraser |
| 8 | n04507155 | umbrella |
| 9 | n12267677 | acorn |

- **Images:** 64 × 64 RGB, built from the raw ILSVRC-2012 files by `src/build_subset.py`, which reproduces the dataset exactly.
- **Splits:**
  - **TRAIN** — the training images of our classes, minus VAL.
  - **VAL** — a stratified 10 % of each class's training images; used for every choice of settings.
  - **TEST** — the 50 official ILSVRC-2012 validation images per class (500 images); used only for final evaluation.
- **Data policy:** the images are never committed to this repository (ImageNet terms of access: non-commercial research and education). Only the split index files and the build report are versioned; the image array is kept on the team's shared Drive.
- Details of the build and the dataset statistics are in `notebooks/cse473-team43-dataset-walkthrough.ipynb` and `results/dataset_report.json`.

## Milestone 1: Encoder and classification

1. **Variational autoencoder.** A convolutional VAE implemented from scratch, trained with a reconstruction term plus β times the KL divergence. Six runs, changing one setting at a time (latent size, β, KL warm-up), are compared on VAL by reconstruction error, KL, negative ELBO, number of active latent units, training time and peak GPU memory. One run is chosen as the team's VAE.
2. **Latent space analysis.** 2-D projection of the latent means, traversals of the most active dimensions, interpolations between classes, and a study of which classes overlap and why.
3. **Classification with the encoder.** A linear probe and an MLP probe on the frozen encoder, the fine-tuned encoder, a supervised baseline with the same architecture, and an ImageNet-pretrained reference (used on TEST only, as an upper reference).
4. **Label efficiency.** The linear probe, fine-tuned encoder and supervised baseline retrained with 10 % of the labels (three seeds), to show where unsupervised pretraining helps.

### Main outputs

| Table | Content |
|---|---|
| 1.1 Dataset | Ten classes and the three splits; images per class and split, files converted or rejected |
| 1.2 VAE settings | Six VAE runs with reconstruction error, KL, negative ELBO, active units, time and memory; the chosen VAE marked |
| 1.3 Classifiers | Linear probe, MLP probe, fine-tuned encoder, supervised baseline, pretrained reference: accuracy, macro-F1, parameters, time, memory |
| 1.4 Label efficiency | The three trainable models at 10 % of the labels (mean ± std over three seeds) next to 100 % |

Figures: example images per class, training curves (reconstruction and KL), reconstructions of VAL images, latent projection, traversals and interpolations, and the TEST confusion matrix of the best classifier.

## Milestone 2: Classifiers, generation and GANs

1. **Advanced classifiers.** Three architectures from different families trained from scratch: a residual CNN, an efficient CNN, and a small vision transformer. The best one by VAL macro-F1 is used for the following studies.
2. **Optimiser study.** The best classifier retrained with SGD (Nesterov), RMSprop, Adam, AdamW and NAdam, with a learning-rate sweep and one key-setting sweep per optimiser, three seeds for the best setting. One update rule is implemented by hand and checked against the library version.
3. **Generation with the decoder.** Unconditional samples and class-conditional samples, with sample quality measured by FID and KID and a classifier-agreement score.
4. **VAE-GAN.** A discriminator trained from scratch is added to the VAE; the VAE and VAE-GAN are compared on reconstructions, samples, FID/KID and the quality of the encoder representation. Training stability issues and failures are documented.
5. **Generated images as training data.** VAE-GAN samples are added to TRAIN at several ratios, at 10 % and 100 % of the labels, to test whether they help, hurt, or make no difference.

### Main outputs

| Table | Content |
|---|---|
| 2.1 Advanced classifiers | Three classifiers, Milestone 1 classifiers and the pretrained reference |
| 2.2 Optimisers | Five optimisers: best VAL accuracy and macro-F1, steps to 90 % of best accuracy, learning-rate sensitivity, training time |
| 2.3 Generation | VAE and VAE-GAN: FID, KID, classifier agreement, reconstruction error, training time |
| 2.4 Representation | Linear probe on the VAE encoder versus the VAE-GAN encoder |
| 2.5 Augmentation | Accuracy and macro-F1 versus synthetic-to-real ratio, at 10 % and 100 % of the labels |
| 2.6 Cost | Parameters, training time, GPU memory, and inference or generation time for every model of both milestones |

Figures: training and validation curves, accuracy versus learning rate for each optimiser, sample grids and per-class samples, VAE versus VAE-GAN reconstructions and interpolations, GAN loss curves and FID during training, accuracy versus synthetic ratio, and failure cases.

## Evaluation protocol

- Everything is fitted on **TRAIN**, every choice is made on **VAL**, and each final model is evaluated **once** on **TEST**.
- All classifiers share the same augmentation, early-stopping rule and maximum number of training steps, with at most eight hyperparameter trials per model.
- Experiments at 10 % of the labels are repeated with three seeds; a difference counts only if it exceeds the spread between seeds.
- Before each main study the team records its expectations in `results/predictions.md`.

## Repository

```
├── src/               source code
├── tests/             unit tests
├── configs/           run configurations
├── notebooks/         dataset walkthrough and analysis notebooks
├── data/splits/       TRAIN / VAL / TEST index files (no images)
├── results/           tables (CSV), figures, run records (runs/), predictions.md
└── report/            milestone reports
```

Every training run writes a JSON record to results/runs/, and the tables are generated from these records. Model weights are kept in cloud storage and listed with SHA-256 hashes in results/checkpoints.csv
