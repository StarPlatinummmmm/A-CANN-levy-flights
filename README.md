# Noisy Adaptation Generates Lévy Flights in Attractor Neural Networks

[![NeurIPS 2021](https://img.shields.io/badge/NeurIPS-2021-334155)](https://proceedings.neurips.cc/paper_files/paper/2021/hash/8c249675aea6c3cbd91661bbae767ff1-Abstract.html)
[![Supplement](https://img.shields.io/badge/Paper-Supplement-1466a0)](https://proceedings.neurips.cc/paper_files/paper/2021/file/8c249675aea6c3cbd91661bbae767ff1-Supplemental.pdf)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-008177)](LICENSE)
[![CANNs](https://img.shields.io/badge/CANNs-1.5.0-008177)](https://pypi.org/project/canns/1.5.0/)

**Xingsi Dong<sup>1,2,3,∗</sup>, Tianhao Chu<sup>1,2,3,∗</sup>, Tiejun Huang<sup>4</sup>, Zilong Ji<sup>1,2,3,†</sup> and Si Wu<sup>1,2,3,†</sup>**

<sup>1</sup> School of Psychology and Cognitive Sciences, Peking University<br>
<sup>2</sup> IDG/McGovern Institute for Brain Research, Peking University<br>
<sup>3</sup> PKU–Tsinghua Center for Life Sciences, Academy for Advanced Interdisciplinary Studies, Peking University<br>
<sup>4</sup> School of Electronics Engineering and Computer Science, Peking University<br>
<sup>∗</sup> Equal contribution · <sup>†</sup> Correspondence to [Zilong Ji](mailto:jizilong@pku.edu.cn) and [Si Wu](mailto:siwu@pku.edu.cn)

![Two projected bump trajectories far from and near the travelling-wave threshold](examples/walks.gif)

*Both paths cover 512 adaptation time constants on the same spatial scale. The Brownian path at μ = 0.25 appears with a 2.5× inset alongside the Lévy path at μ = 0.05. Both use γ = 0.6 (Lévy–Brownian boundary μ = 0.18).*

## Overview

Near the travelling-wave boundary of a continuous attractor network, fluctuations in firing-rate adaptation interrupt local Brownian motion with long jumps. These intermittent excursions produce Lévy flights in the space of attractor states. In a Hopfield-like network, the same mechanism drives bursts of recall among discrete memories, suggesting a neural basis for the irregular timing of human free recall.

At γ = 0.6, the ratio of the 99th percentile to the median step rises from **3.64 to 26.05** in the [projected model](examples/figure3.pdf) and from **2.56 to 47.00** in the [full neural field](examples/field.pdf) as μ falls from 0.95 to 0.05. In the [discrete network](examples/figure4.pdf), 288 trials yield 6,331 intervals before the first repeat. Over 10–100 time units the simulated density gives **αₛᵢₘ = 1.205** by log–log regression and **1.094** by discrete maximum likelihood. In [lower-gain simulations](examples/intervals.pdf) over the same interval range, the regression estimates fall to **0.878** at m = 0.32 and **0.845** at m = 0.24. The [interval analysis](validation/README.md) reports uncertainty and sensitivity to the fit window.

The simulations use [CANNs](https://pypi.org/project/canns/) for the dynamics and [canns-lib](https://pypi.org/project/canns-lib/) for periodic geometry.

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
| `python reproduce.py reduced` | Projected walks, lag exponents and a full-field search across μ = 0 | [Figure 3](examples/figure3.pdf) |
| `python reproduce.py field` | Two distances to threshold × two noise conditions × four seeds | [Field](examples/field.pdf) |
| `python reproduce.py recall` | Discrete memory, first returns, gain and layout controls, and fixed-point probes | [Figure 4](examples/figure4.pdf) · [Controls](examples/returns.pdf) · [Interval fits](examples/intervals.pdf) |
| `python reproduce.py figures` | Rebuild the plates and animation from the three runs | [Walks](examples/walks.gif) |
| `python reproduce.py validate` | Check trajectories and summary statistics | [Metrics](validation/metrics.json) |

See [parameters](PARAMETERS.md), [reproduction instructions](REPRODUCIBILITY.md), [figure coverage](COVERAGE.md) and [numerical results](validation/README.md).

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

## License

The reproduction code is available under the [MIT License](LICENSE).

## Related A-CANN repositories

- [Forward and reverse theta sequences](https://github.com/StarPlatinummmmm/A-CANN-place-cell-theta-sweeps) · eLife 2024
- [Alternating theta sweeps](https://github.com/StarPlatinummmmm/A-CANN-alternating-theta-sweeps) · Current Biology 2025
- [Hippocampal replay](https://github.com/StarPlatinummmmm/A-CANN-hippocampal-replay) · Nature Communications 2026
- [Information broadcasting](https://github.com/StarPlatinummmmm/A-CANN-information-broadcasting) · Private repository
