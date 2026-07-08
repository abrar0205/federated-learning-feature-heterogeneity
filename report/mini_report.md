# Mini Report

**Title:** Federated Learning under Client Feature Heterogeneity: FedAvg vs FedBN on CIFAR-10

**Author:** Abrar

**Type:** Lightweight preparation benchmark (not a medical segmentation study)

---

## Abstract

Federated learning (FL) enables multiple institutions to train a shared model
without centralising their data, which is especially relevant in medical
imaging. A central practical challenge is *client feature heterogeneity*:
different hospitals use different scanners and acquisition protocols, so image
appearance differs across sites even when the labels are comparable. This report
describes a small, plain-PyTorch benchmark that simulates such heterogeneity on
CIFAR-10 by giving five simulated clients distinct image styles (normal, darker,
higher-contrast, noisy, blurry), and compares two classic aggregation
strategies: **FedAvg**, which averages all model parameters, and **FedBN**, which
averages all parameters *except* the BatchNorm layers, keeping normalisation
local to each client. The goal is educational: to build and understand a working
FL loop and the effect of local BatchNorm under feature shift, as preparation for
a Master's thesis on federated learning for heterogeneous medical image
segmentation.

## Research question

> How does FedBN compare to FedAvg under simulated client feature heterogeneity
> in federated image classification?

Concretely, we ask whether keeping BatchNorm layers local (FedBN) improves
global accuracy and/or reduces the accuracy dispersion across heterogeneous
clients, relative to standard FedAvg.

## Method

- **Task/data:** CIFAR-10 image classification, IID label split across 5 clients.
- **Feature heterogeneity:** each client applies a fixed style transform to its
  images — client 0 normal, client 1 darker, client 2 higher contrast, client 3
  additive Gaussian noise, client 4 Gaussian blur. Only `P(x)` changes; `P(y|x)`
  is unchanged.
- **Model:** a small CNN with BatchNorm after each convolutional block and after
  the hidden fully-connected layer.
- **FedAvg:** sample-weighted average of **all** parameters, including BatchNorm
  affine parameters and running statistics.
- **FedBN:** identical to FedAvg but the BatchNorm parameters and running
  statistics are **excluded** from aggregation; each client retains its own,
  yielding a personalised model per client.
- **Evaluation:** each client is evaluated on its own styled test partition using
  the model it would deploy (shared global model for FedAvg; shared feature
  extractor + local BatchNorm for FedBN). We report a sample-weighted global
  accuracy/loss across all clients, plus the mean and standard deviation of the
  per-client accuracies.

## Experimental setup

| Setting                    | Value                         |
|----------------------------|-------------------------------|
| Clients                    | 5                             |
| Communication rounds       | 10                            |
| Local epochs               | 1                             |
| Batch size                 | 64                            |
| Optimiser                  | SGD (lr = 0.01, momentum 0.9) |
| Loss                       | Cross-entropy                 |
| Train samples / client     | 2000 (subsampled for CPU)     |
| Test samples / client      | 1000                          |
| Random seed                | 42                            |
| Framework                  | Plain PyTorch (CPU/CUDA)      |

Reproduce with:
```bash
python src/main.py --config configs/fedavg_feature_skew.yaml
python src/main.py --config configs/fedbn_feature_skew.yaml
python src/visualization/plot_results.py
```

## Results

Results below are for the default configuration (`seed 42`, CPU) and are
reproducible from `experiments/results.csv`.

**Final round (round 10):**

| Algorithm | Final global accuracy | Final mean client accuracy | Final client-accuracy std |
|-----------|:---------------------:|:--------------------------:|:-------------------------:|
| FedAvg    |         0.506         |           0.506            |           0.080           |
| FedBN     |         0.513         |           0.513            |           0.082           |

**Per-client final accuracy:**

| Client | Style    | FedAvg | FedBN |
|:------:|----------|:------:|:-----:|
|   0    | normal   | 0.638  | 0.602 |
|   1    | dark     | 0.425  | 0.484 |
|   2    | contrast | 0.559  | 0.567 |
|   3    | noise    | 0.453  | 0.369 |
|   4    | blur     | 0.456  | 0.543 |

Both methods learn steadily (global accuracy rises from ~0.31–0.36 in round 1 to
~0.51 by round 10). FedBN starts higher and more uniformly (round-1 accuracy
0.358 vs 0.309; round-1 std 0.052 vs 0.087) and ends marginally ahead on global
accuracy. Figures: `experiments/plots/accuracy_vs_rounds.png`,
`experiments/plots/loss_vs_rounds.png`,
`experiments/plots/final_accuracy_comparison.png`.

## Discussion

The observed behaviour is broadly consistent with the FedBN literature, with an
informative nuance. FedBN's clearest advantage is *early* in training: after one
round it is already ahead on both global accuracy and cross-client uniformity,
because each client normalises activations with statistics matched to its own
image style instead of a blended global one. By the final round the global
accuracy gap is small (0.513 vs 0.506), which is expected given the small model,
subsampled data, and short 10-round schedule.

The per-client breakdown is the most interesting part. FedBN improves the
clients whose style shift preserves image content — dark (+0.059), blur (+0.087),
and marginally contrast — which is exactly the covariate-shift regime it targets.
It does *not* help the noisy client (−0.084): additive Gaussian noise removes
information rather than merely re-styling it, so keeping BatchNorm local cannot
recover what the noise destroyed, and the normal client dips slightly too. In
other words, local BatchNorm addresses *feature/appearance* shift specifically,
not degradation or information loss — a useful distinction to carry into the
medical setting, where scanner/protocol differences are often style-like (a good
fit for FedBN) whereas low-dose/noise artefacts are not.

## Limitations

- CIFAR-10 with synthetic transforms is only a proxy for real scanner/protocol
  shift; it does not model true medical-image physics.
- Classification, not segmentation; small model; few rounds; subsampled data.
- IID label split isolates feature shift but ignores label/quantity skew present
  in real multi-site data.
- Results depend on the random seed and hyper-parameters; no extensive tuning or
  multi-seed averaging is performed.

## Future work toward medical image segmentation

1. Replace the classifier with a small **U-Net** and switch to a segmentation
   task (Dice/IoU metrics) on a toy or public dataset.
2. Use **realistic multi-site / multi-scanner** data instead of synthetic style
   transforms.
3. Compare additional heterogeneity-aware strategies (FedProx, SiloBN,
   personalised FL) and evaluate generalisation to **unseen sites**.
4. Combine feature shift with label/quantity skew to better reflect real
   federated medical settings.

## References

- H. B. McMahan et al., *Communication-Efficient Learning of Deep Networks from
  Decentralized Data*, AISTATS 2017.
- X. Li et al., *FedBN: Federated Learning on Non-IID Features via Local Batch
  Normalization*, ICLR 2021.
