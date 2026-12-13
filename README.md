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

*Projected motion over 512 adaptation time constants. Each panel has its own spatial scale. The two paths use the same noise ratio and differ in their distance to the travelling-wave threshold.*

## Overview

Near the onset of spontaneous motion, noisy adaptation changes how far a bump moves. In the projected model, long displacements interrupt local exploration. Across 144 walks per condition, the ratio of the 99th percentile to the median step rises from **3.64 to 26.05** as μ falls from 0.95 to 0.05 at γ = 0.6.

The full simulations use [CANNs](https://pypi.org/project/canns/) for neural dynamics and [canns-lib](https://pypi.org/project/canns-lib/) for periodic geometry. In the [continuous field](examples/field.pdf), a shared fluctuation in adaptation produces long excursions near the travelling-wave threshold. Independent fluctuations of the same per-neuron variance give much shorter relative tails.

In the [discrete network](examples/figure4.pdf), Hebbian weights store 1,600 patterns on a two-dimensional sheet. Retrieval proceeds in bursts. Across 96 starting cues, the median number of items recalled before the first repeat is **20.5** with shared fluctuations and **5** with independent fluctuations. The [paired trials](examples/returns.pdf) separate first-repeat recall from continuing exploration.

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
| `python reproduce.py field` | Two distances to threshold × two noise conditions × four seeds | [Field](examples/field.pdf) |
| `python reproduce.py recall` | Discrete memory, first returns and fixed-point probes | [Figure 4](examples/figure4.pdf) · [Controls](examples/returns.pdf) |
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
