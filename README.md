# Visual Place Recognition Project (a.y. 2026-27)

Baselines for visual place recognition: a ResNet pre-trained on ImageNet,
fine-tuned on GSV-XS, followed by an aggregation layer (GAP, GeM, NetVLAD or
SALAD), and evaluated on SF-XS, Tokyo-XS and SVOX.

> [!NOTE]
> The GeM, NetVLAD and SALAD aggregations are not implemented yet and raise
> `NotImplementedError`. Training and evaluation work with GAP.

## Setup

```bash
conda create -n vpr-project python=3.11
conda activate vpr-project
python -m pip install --upgrade pip
python -m pip install -e .
```

The dependencies are declared in [`pyproject.toml`](./pyproject.toml). In
Google Colab, select a GPU runtime and use
[`notebooks/colab_runner.ipynb`](./notebooks/colab_runner.ipynb), which copies
the data from Google Drive, launches the runs and resumes them.

## Data

Run `python download_datasets.py` to download and extract the datasets under
`data/`. The default training directory is `data/gsv_xs/train`. Evaluation
expects SF-XS and Tokyo-XS test sets, and the SVOX gallery plus its five
condition-specific query folders, under `data/`.

The expected layout is:

```text
data/
├── gsv_xs/
│   └── train/
├── sf_xs/
│   └── test/
│       ├── database/
│       └── queries/
├── tokyo_xs/
│   └── test/
│       ├── database/
│       └── queries/
└── svox/
    └── images/
        └── test/
            ├── gallery/
            ├── queries_snow/
            ├── queries_rain/
            ├── queries_sun/
            ├── queries_night/
            └── queries_overcast/
```

## Model

| Module | Content |
|---|---|
| [`models/backbone.py`](./models/backbone.py) | ResNet up to `--crop-layer`, with the stages before `--train-from` frozen |
| [`models/aggregators/`](./models/aggregators/) | one file per aggregation and the `AGGREGATORS` registry |
| [`models/vpr_model.py`](./models/vpr_model.py) | backbone, aggregation and final L2 normalization |

- `--crop-layer conv4` keeps the network up to torchvision `layer3` (256
  channels for ResNet18), `conv5` up to `layer4` (512 channels). The layers
  after the crop are not part of the model.
- `--train-from {none,layer1,layer2,layer3,layer4,all}` is the first trained
  stage; the previous ones are frozen. `none` freezes the backbone.
- BatchNorm layers always use the ImageNet running statistics.
- `--aggregation` selects the aggregation, `--agg-config` passes its
  hyperparameters as a JSON object, e.g. `--agg-config '{"clusters": 64}'`.

### Adding an aggregation

An aggregation is a subclass of
[`Aggregator`](./models/aggregators/base.py):

- `__init__(self, in_channels, ...)`: the hyperparameters are keyword
  arguments with a default value;
- `output_dim`: property with the descriptor dimensionality;
- `forward(features)`: from `[B, C, H, W]` to `[B, D]`. The model applies the
  final L2 normalization;
- `init_from_features(features)`, optional: called once before the first
  epoch with `[N, C]` local features of training images;
- `epoch_stats()`, optional: dictionary of numbers saved at every epoch under
  `aggregator_stats` in `training_history.json`.

The class is then added to `AGGREGATORS` in
[`models/aggregators/__init__.py`](./models/aggregators/__init__.py).
Command line, optimizer, checkpoints and evaluation need no change.

## Training

```bash
python main.py --mode train \
  --train-dir data/gsv_xs/train \
  --aggregation gap --crop-layer conv4 --train-from layer3 \
  --output-dir artifacts/my-run
```

Images are resized to 224 x 224 for both training and evaluation. The main
options are listed below; `python main.py --help` shows all of them with their
default values.

| Option | Meaning |
|---|---|
| `--optimizer {sgd,adam,adamw}` | optimizer |
| `--lr-backbone`, `--lr-head` | learning rates of the backbone and of the aggregation layer |
| `--scheduler {none,cosine}`, `--warmup-steps` | constant rate, or cosine decay to zero after a linear warmup |
| `--augmentation {none,randaugment}` | training augmentation |
| `--similarity-margin` | margin of the contrastive loss |
| `--batch-size`, `--images-per-place` | places per batch and images of each place |
| `--steps-per-epoch` | maximum steps of an epoch, which also ends when every training place was used |

### Loss

[`contrastive_loss`](./utils.py) uses the cosine similarity `s` of every pair of
images in the batch: `1 - s` for two images of the same place,
`max(0, s - margin)` for two different places. The two terms are averaged
separately over their non-zero values and added.

Since the average covers only the non-zero values, the loss alone does not show
how many pairs still contribute. `training_history.json` therefore also reports,
under `training_pairs`, the mean similarity of the two kinds of pairs and the
fraction of pairs of different places above the margin.

### GSV-XS split and validation

Places with images within 25 m of each other in the same UTM zone form a
group, also through chains of places, and each group is assigned as a whole to
training or validation. No validation image is therefore within 25 m of a
training image. The split depends on `--split-seed` and `--val-fraction`, not
on `--seed`; its hash is saved as `training_split_hash`.

At the end of every epoch, one image per validation place is the query and all
the other images of the validation places form the database. Positives follow
the rule of the test sets: within 25 m, in the same UTM zone.
`--val-max-places` validates on a fixed subset of the validation places
without changing the split.

The best epoch has the highest validation R@1; ties are broken by R@5 and then
by the earlier epoch.

### Output and resuming

Every epoch writes `last.pt`, `best.pt` when the validation improves, and
`training_history.json` with loss, pair similarities, steps, speed, learning rates, durations,
peak GPU memory and validation recall.

A run continues from `last.pt` with the same settings:

```bash
python main.py --mode train \
  --train-dir data/gsv_xs/train \
  --aggregation gap --crop-layer conv4 --train-from layer3 \
  --output-dir artifacts/my-run \
  --resume artifacts/my-run/last.pt
```

A setting that changes the training and differs from the checkpoint is
reported as an error. `--epochs` is the total number of epochs: it can be
increased with `--scheduler none`, not with `cosine`, whose learning rates
depend on it. Keep the output directory on persistent storage, such as Google
Drive in Colab.

## Evaluation

A checkpoint is evaluated with the model configuration it contains, so no
model option is needed:

```bash
python main.py --mode evaluate \
  --data-root data \
  --checkpoint artifacts/my-run/best.pt \
  --output-dir artifacts/my-run
```

The network without fine-tuning is ResNet18 with global average pooling.
`conv5` pools the final convolutional feature map (512-d); `conv4` (256-d) uses
the same crop as the default training configuration; `both` evaluates the two.
Results are written to `<output-dir>/gap_<crop>`:

```bash
python main.py --mode evaluate \
  --data-root data \
  --eval-pretrained conv5 \
  --output-dir artifacts/pretrained
```

`--eval-datasets` restricts the evaluation to some of `sf_xs`, `tokyo_xs` and
`svox`. SVOX is reported separately for each condition.

`results.json` contains the model configuration, the descriptor dimensionality
and the metrics; it is updated after each test set. A database image is a
positive when it is within 25 m of the query (`--positive-dist-threshold`),
according to the UTM coordinates in the filenames.

| Field | Meaning |
|---|---|
| `R@1`, `R@5`, `R@10`, `R@20` | recall over the queries with at least one positive |
| `all_queries` | recall over all queries; those without positives count as errors |
| `queries_evaluated`, `queries_without_positives` | number of queries included and excluded |

## Tables and figures

Three scripts turn the outputs of the runs into material for a paper. They
accept paths or quoted glob patterns and write to `artifacts/` by default;
`--help` lists all the options.

```bash
# Recall table in Markdown and LaTeX (booktabs)
python scripts/make_tables.py "artifacts/pretrained/*/results.json" \
  "artifacts/final/*/results.json" --output-dir artifacts/tables

# Loss, validation R@1 and pair similarities for each epoch
python scripts/plot_history.py "artifacts/final/*/training_history.json" \
  --output artifacts/figures/training

# Queries and first five retrieved images, for one or two models
python scripts/qualitative.py --checkpoint artifacts/gap-run/best.pt \
  --compare artifacts/salad-run/best.pt \
  --dataset svox --condition night --output artifacts/figures/night
```

- **`make_tables.py`** uses the recall over the queries with at least one
  positive; `--all-queries` uses all of them. `--include-conv4` adds the
  network without fine-tuning cropped at `conv4`. Several files of one method
  are reported as mean and sample standard deviation: they must be runs that
  differ only in the seed, which is checked in the `training_history.json`
  next to each `results.json`.
- **`plot_history.py`** names each curve after its method. Runs of the same
  method with different settings need `--labels`, one name per file.
- **`qualitative.py`** draws the queries at random with a fixed `--seed`,
  among those with at least one positive. A green border marks an image within
  25 m of the query, a red one an image farther away. With `--compare` the
  queries are those that only one of the two models gets right at rank 1. The
  selected queries and the counts are saved in a JSON file.

## Tests

```bash
python -m pip install -e ".[test]"
python -m pytest
```

The tests run on CPU, without network access, on a small synthetic dataset
generated by [`tests/make_fake_data.py`](./tests/make_fake_data.py).
