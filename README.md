# Federated Learning under Client Feature Heterogeneity: FedAvg vs FedBN on CIFAR-10

A small, self-contained, **plain-PyTorch** benchmark that compares two classic
federated learning aggregation strategies — **FedAvg** and **FedBN** — under
simulated **client feature heterogeneity** on CIFAR-10.

> **Scope / honesty note.** This is **not** a medical image segmentation
> project. It is a lightweight *preparation benchmark* that I built to learn the
> core ideas of federated learning before starting a Master's thesis on
> federated learning for heterogeneous medical image segmentation. The feature
> heterogeneity here is *inspired by* scanner/acquisition differences between
> hospitals, but it is simulated with simple CIFAR-10 image transformations. No
> medical data, no BraTS/ImageCAS, and no novel method are involved.

---

## Motivation

### Why federated learning?
Federated Learning (FL) lets multiple parties (e.g. hospitals) collaboratively
train a shared model **without moving their raw data off-site**. Only model
updates are exchanged. This is attractive in healthcare, where data is
privacy-sensitive, siloed, and often cannot legally leave the institution.

### Why does feature heterogeneity matter?
In practice the clients' data are **not** identically distributed. A common and
important case in medical imaging is **feature (covariate) shift**: different
hospitals use different scanners, vendors, field strengths, and acquisition
protocols, so the *appearance/style* of the images differs even when the
underlying anatomy and labels are comparable. Formally, `P(x)` changes across
sites while `P(y | x)` stays roughly the same.

Standard FedAvg averages **all** model weights, **including BatchNorm
statistics**. When client input distributions differ, forcing a single shared
set of normalisation statistics can hurt performance and make training less
stable. **FedBN** addresses exactly this.

### How this maps onto CIFAR-10
We simulate 5 "sites" by applying a fixed style transform to each client's
images. The label distribution is kept identical (IID) across clients, so the
**only** difference between clients is image appearance:

| Client | Style              | Simulated real-world analogy         |
|:------:|--------------------|--------------------------------------|
|   0    | normal             | reference scanner                    |
|   1    | darker             | lower exposure / different intensity |
|   2    | higher contrast    | different windowing / contrast agent |
|   3    | Gaussian noise     | noisier acquisition / low-dose       |
|   4    | Gaussian blur      | lower resolution / motion blur       |

---

## Algorithms

### FedAvg (Federated Averaging)
Each communication round:
1. the server broadcasts the global model to all clients,
2. each client trains locally for a few steps,
3. clients return their weights,
4. the server averages **all** parameters, weighted by each client's number of
   local samples:

$$
w_{\text{global}} = \sum_{k} \frac{n_k}{n_{\text{total}}}\, w_k
$$

This average **includes** the BatchNorm affine parameters and the BatchNorm
running statistics.

### FedBN (Federated learning with local BatchNorm)
FedBN is a tiny change to FedAvg: **do not aggregate the BatchNorm layers.**
Each client keeps its **own** BatchNorm parameters (`weight`, `bias`) and running
statistics (`running_mean`, `running_var`, `num_batches_tracked`) local, while
still sharing/aggregating the convolutional and linear layers.

**Why it helps under feature heterogeneity:** BatchNorm normalises activations
using statistics estimated from the data. When clients have different image
styles, their activation statistics genuinely differ. Averaging them (FedAvg)
blends incompatible distributions. Keeping BatchNorm **local** lets each client
absorb its own feature shift in the normalisation layers, while the rest of the
network is still learned collaboratively. The result is a *personalised* model
per client that typically trains more stably and reaches higher, more uniform
accuracy across heterogeneous clients.

### Connection to multi-site medical imaging
Site-specific BatchNorm is a well-known, lightweight way to handle scanner /
protocol differences across hospitals. This benchmark is a minimal sandbox for
that intuition before scaling up to real, heterogeneous medical images and to
segmentation tasks.

---

## Repository structure

```
federated-learning-feature-heterogeneity/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── fedavg_feature_skew.yaml
│   └── fedbn_feature_skew.yaml
├── src/
│   ├── main.py                     # federated training loop + logging
│   ├── utils.py                    # seeding, device, helpers
│   ├── data/
│   │   ├── cifar10_clients.py      # IID split into styled clients
│   │   └── transforms.py           # per-client feature transforms
│   ├── models/
│   │   └── simple_cnn.py           # small CNN with BatchNorm
│   ├── federated/
│   │   ├── client.py               # local training / evaluation
│   │   ├── server.py               # global state + broadcast
│   │   ├── fedavg.py               # average ALL parameters
│   │   └── fedbn.py                # average all EXCEPT BatchNorm
│   └── visualization/
│       └── plot_results.py         # plots from results.csv
├── experiments/
│   ├── results.csv                 # metrics logged here
│   └── plots/                      # generated figures
└── report/
    └── mini_report.md
```

---

## Setup

Requires Python 3.9+.

```bash
# 1. (optional) create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt
```

Everything runs on **CPU** by default; CUDA is used automatically if available
(`device: auto` in the configs). CIFAR-10 is downloaded automatically on first
run into `data/`.

---

## How to run

### FedAvg
```bash
python src/main.py --config configs/fedavg_feature_skew.yaml
```

### FedBN
```bash
python src/main.py --config configs/fedbn_feature_skew.yaml
```

Each run appends its per-round metrics to `experiments/results.csv` (re-running
the same algorithm overwrites its previous rows, so the CSV always holds the
latest FedAvg **and** FedBN results side by side).

### Generate plots
After running **both** algorithms:
```bash
python src/visualization/plot_results.py
```
This writes three figures into `experiments/plots/`:
- `accuracy_vs_rounds.png`
- `loss_vs_rounds.png`
- `final_accuracy_comparison.png`

### Default (lightweight) settings
`5 clients`, `10 communication rounds`, `1 local epoch`, `batch size 64`,
`lr 0.01`, `momentum 0.9`, `seed 42`, and `2000 train / 1000 test` samples per
client (subsampled to keep CPU runs fast). Set
`train_samples_per_client: null` / `test_samples_per_client: null` in the
configs to use the full CIFAR-10 partition.

---

## Metrics logged

`experiments/results.csv` contains one row per (round, algorithm):

| column            | meaning                                                        |
|-------------------|----------------------------------------------------------------|
| `round`           | communication round index                                      |
| `algorithm`       | `fedavg` or `fedbn`                                             |
| `global_acc`      | sample-weighted accuracy over the union of all client test sets|
| `global_loss`     | sample-weighted cross-entropy over all client test sets        |
| `mean_client_acc` | mean of the per-client test accuracies                         |
| `std_client_acc`  | standard deviation across per-client accuracies (dispersion)   |
| `client{i}_acc`   | individual client test accuracy (extra detail)                 |

For FedAvg every client is evaluated with the shared global model; for FedBN
every client is evaluated with the shared feature extractor **plus its own local
BatchNorm**, which is how the models are actually deployed.

---

## Results

All numbers below are from the default lightweight setup (5 clients, 10 rounds,
1 local epoch, batch size 64, 2000 train / 1000 test samples per client) on CPU
with `seed 42`. They are fully reproducible: re-running the two commands above
regenerates the same `experiments/results.csv`.

### Final round (round 10)

| Algorithm | Global accuracy | Mean client accuracy | Client-accuracy std |
|-----------|:---------------:|:--------------------:|:-------------------:|
| FedAvg    |      0.506      |        0.506         |        0.080        |
| FedBN     |    **0.513**    |      **0.513**       |        0.082        |

### Per-client final accuracy

| Client | Simulated style | FedAvg | FedBN | Δ (FedBN − FedAvg) |
|:------:|-----------------|:------:|:-----:|:------------------:|
|   0    | normal          | 0.638  | 0.602 |       −0.036       |
|   1    | dark            | 0.425  | 0.484 |     **+0.059**     |
|   2    | contrast        | 0.559  | 0.567 |       +0.008       |
|   3    | noise           | 0.453  | 0.369 |       −0.084       |
|   4    | blur            | 0.456  | 0.543 |     **+0.087**     |

### What the results show

- **FedBN converges faster and more uniformly at the start.** After a single
  round it already reaches 35.8% global accuracy versus 30.9% for FedAvg, with a
  noticeably tighter spread across clients (std 0.052 vs 0.087). Because each
  client normalises with BatchNorm statistics matched to its own image style,
  the styled clients are not held back by a blended global normalisation.
- **FedBN helps the style-shifted clients whose content is preserved** — dark
  (+5.9 pts), blur (+8.7 pts), and marginally contrast — which is exactly the
  covariate-shift case it targets.
- **FedBN does not help every client.** The noisy client (client 3) is worse
  under FedBN here (−8.4 pts): additive Gaussian noise removes information rather
  than just re-styling it, so local BatchNorm cannot recover it, and the normal
  client dips slightly too. This is an honest, seed-dependent nuance rather than
  a uniform win.
- **Final global accuracy is close** (51.3% vs 50.6%). At this deliberately small
  scale the headline gap is modest; the value of the benchmark is demonstrating
  the *mechanism* of local BatchNorm under feature shift, not chasing a large
  number.

### Figures

Global test accuracy per communication round:

![Accuracy vs communication rounds](experiments/plots/accuracy_vs_rounds.png)

Global test loss per communication round:

![Loss vs communication rounds](experiments/plots/loss_vs_rounds.png)

Final-round accuracy (error bars = standard deviation across clients):

![Final accuracy comparison](experiments/plots/final_accuracy_comparison.png)

---

## Limitations

- CIFAR-10 natural images are only a **proxy** for medical images; the simulated
  styles are hand-crafted and do not capture true scanner physics.
- The task is **classification**, not segmentation.
- Small model, few rounds, one local epoch, and subsampled data: results are
  indicative, not state-of-the-art, and can vary with the seed.
- The split is IID in labels (pure feature shift); real sites also differ in
  label distribution, class prevalence, and dataset size.
- Only two strategies (FedAvg, FedBN) and a single hyper-parameter setting are
  compared.

## Future work

- Move from classification to **segmentation** (e.g. a small U-Net on a toy or
  public medical dataset).
- Use **realistic domain shifts** (real multi-scanner / multi-site data) instead
  of synthetic transforms.
- Add more strategies for heterogeneity (FedProx, SiloBN, FedBN variants,
  personalised FL) and stronger evaluation (per-site + unseen-site tests).
- Study label/quantity skew in addition to feature skew.

## References

- McMahan et al., *Communication-Efficient Learning of Deep Networks from
  Decentralized Data* (FedAvg), AISTATS 2017.
- Li et al., *FedBN: Federated Learning on Non-IID Features via Local Batch
  Normalization*, ICLR 2021.
