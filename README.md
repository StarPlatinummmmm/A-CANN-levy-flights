# Noisy Adaptation Generates Lévy Flights in Attractor Neural Networks

[![NeurIPS 2021](https://img.shields.io/badge/NeurIPS-2021-334155)](https://proceedings.neurips.cc/paper_files/paper/2021/hash/8c249675aea6c3cbd91661bbae767ff1-Abstract.html)
[![Supplement](https://img.shields.io/badge/Paper-Supplement-1466a0)](https://proceedings.neurips.cc/paper_files/paper/2021/file/8c249675aea6c3cbd91661bbae767ff1-Supplemental.pdf)
[![CANNs](https://img.shields.io/badge/CANNs-1.5.0-008177)](https://pypi.org/project/canns/1.5.0/)

**Xingsi Dong<sup>1,2,3,∗</sup>, Tianhao Chu<sup>1,2,3,∗</sup>, Tiejun Huang<sup>4</sup>, Zilong Ji<sup>1,2,3,†</sup> and Si Wu<sup>1,2,3,†</sup>**

<sup>1</sup> School of Psychology and Cognitive Sciences, Peking University<br>
<sup>2</sup> IDG/McGovern Institute for Brain Research, Peking University<br>
<sup>3</sup> PKU–Tsinghua Center for Life Sciences, Academy for Advanced Interdisciplinary Studies, Peking University<br>
<sup>4</sup> School of Electronics Engineering and Computer Science, Peking University<br>
<sup>∗</sup> Equal contribution · <sup>†</sup> Correspondence to [Zilong Ji](mailto:jizilong@pku.edu.cn) and [Si Wu](mailto:siwu@pku.edu.cn)

![Two projected bump trajectories far from and near the travelling-wave threshold](examples/walks.gif)

*Projected motion over 512 adaptation time constants. Each panel has its own spatial scale. The two paths use the same noise ratio and differ in their distance to the travelling-wave threshold.*

## Overview

Near the onset of spontaneous motion, noisy adaptation changes how far a bump moves. In the projected model, long displacements interrupt local exploration. Across 144 walks per condition, the ratio of the 99th percentile to the median step rises from **3.64 to 26.05** as μ falls from 0.95 to 0.05 at γ = 0.6.

This reconstruction follows the projected stochastic equations, the nonlinear two-dimensional field and the discrete Hebbian memory network. The field uses [CANNs](https://pypi.org/project/canns/) and [canns-lib](https://pypi.org/project/canns-lib/) for state updates and toroidal geometry. [Coverage](COVERAGE.md) separates these simulations from measurements extracted from the paper.

## Quick start

Use Python 3.11–3.13 in a fresh environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py all
```

## Experiments

| Command | Output | Preview |
|---|---|---|
| `python reproduce.py reduced` | Projected walks, lag exponents and search scores | [Figure 3](examples/figure3.pdf) |
| `python reproduce.py field` | Nonlinear field, two conditions × four seeds | [Field](examples/field.pdf) |
| `python reproduce.py recall` | Hebbian recall, three conditions × three layouts | [Figure 4](examples/figure4.pdf) |
| `python reproduce.py figures` | Rebuild the plates and animation from the three runs | [Walks](examples/walks.gif) |
| `python reproduce.py validate` | Check trajectories and summary statistics | [Metrics](validation/metrics.json) |

See [parameters](PARAMETERS.md), [reproduction instructions](REPRODUCIBILITY.md) and [numerical results](validation/README.md).

## Citation

```bibtex
@inproceedings{dong2021noisy,
  title = {Noisy Adaptation Generates {Lévy} Flights in Attractor Neural Networks},
  author = {Dong, Xingsi and Chu, Tianhao and Huang, Tiejun and Ji, Zilong and Wu, Si},
  booktitle = {Advances in Neural Information Processing Systems},
  volume = {34},
  year = {2021},
  url = {https://proceedings.neurips.cc/paper_files/paper/2021/hash/8c249675aea6c3cbd91661bbae767ff1-Abstract.html}
}
```
