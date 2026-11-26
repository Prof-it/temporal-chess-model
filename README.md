# Temporal Conditioning for Human Behavioral Cloning in Chess

Code, weights and results for the IEEE GEM 2026 paper
([arXiv](https://arxiv.org/abs/2611.33106), [IEEE](https://doi.org/10.1109/GEM72276.2026.11747060)).

If you just want to play against the model, use
[Marvin](https://github.com/zingalorp/Marvin). It runs it as a UCI engine or
through a simple GUI, with newer models than the ones evaluated here.

Behavioral cloning models in chess predict human moves from the board while
ignoring the clock, yet time pressure is a major determinant of how humans play.
This work extends a Chessformer-style encoder with learned temporal
conditioning tokens (time control, both players' clocks, recent tempo) plus
behavioral heads for thinking time and resignation.

Compared to an otherwise identical time-blind twin, temporal conditioning gives
+0.73 pp accuracy overall and +2.45 pp in critical time trouble. It also lets
the sampled policy reproduce the drop in human move quality under time
pressure, which the time-blind model underestimates by around 15 centipawns on average.

## What the model sees

Alongside the board, the model gets four temporal signals, each as its own
token:

| Signal | Concretely |
|---|---|
| Time control | Base time and increment, e.g. 180+2 |
| Your clock | Seconds left for the side to move |
| Opponent's clock | Seconds left for the other side |
| Recent tempo | Time spent on each of the last eight plies |

## Install

To run the engine from this repo you only need the ONNX weights and a small
runtime:

```bash
git clone https://github.com/Prof-it/temporal-chess-model.git
cd temporal-chess-model
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements-engine.txt

python download_assets.py --engine                   # the default model, 89 MB
python download_assets.py --engine --model 79m-cond  # or pick another
```

These are the models evaluated in the paper. The full list is on
[Hugging Face](https://huggingface.co/holymolyyy/temporal-chess-model). To compare against the time-blind baseline
(`23m-blind`), use the step-matched `-1m` models.

To train or reproduce the paper you need the full `requirements.txt`; see
[REPRODUCE.md](REPRODUCE.md).

## Repository layout

```
model.py               Maia3Net: backbone + temporal conditioning + behavioral heads
train.py               training loop and CLI
dataset.py             parquet shard loader
download_assets.py     fetch weights and evaluation data

build_dataset/         Lichess to balanced parquet pipeline, and the test-set builder
evaluation/            the harness behind every table and figure
inference/             ONNX runtime, MCTS, UCI engine
scripts/               paper pipeline, engine launchers, ONNX export, release tooling
results/               metrics, tables and figures as reported in the paper
manifests/             dataset and checkpoint provenance
tests/                 smoke tests and the checkpoint regression gate
```

## Citation

```bibtex
@inproceedings{dziwniel2026temporal,
  author        = {Dziwniel, Victor and Lu, Tianxiang},
  title         = {Temporal Conditioning for Human Behavioral Cloning in Chess},
  booktitle     = {Proceedings of the 2026 IEEE Gaming, Entertainment, and Media Conference (GEM)},
  address       = {Berlin, Germany},
  year          = {2026},
  pages         = {1--6},
  publisher     = {IEEE},
  doi           = {10.1109/GEM72276.2026.11747060},
  url           = {https://arxiv.org/abs/2611.33106},
  eprint        = {2611.33106},
  archivePrefix = {arXiv}
}
```

## Acknowledgments

- [Lichess](https://database.lichess.org) for the open game database
- The [CSSLab Maia-3](https://github.com/CSSLab/maia3) team, whose Chessformer
  backbone this reproduces and extends, and whose released checkpoints are the
  comparison baseline
- [Stockfish](https://stockfishchess.org) and
  [python-chess](https://python-chess.readthedocs.io)

## License

AGPL-3.0
