# TRACE

**[Test-Time Graph Recalibration: Enhancing Robust Zero-Shot Inference for Graph Foundation Models](https://openreview.net/pdf?id=2vn2dWrcD4)**<br>
Chunchun Chen, Zhen Luo, Xing Wei, Yuxing Zhang, Xiaofeng Cao, Rui Fan, Ambuj Singh, Wei Ye<br>
*The Fortieth Annual Conference on Neural Information Processing Systems (NeurIPS 2026)*

> **Abstract:** This work investigates robust graph learning within graph foundation models. Prior studies primarily rely on data-centric structural purification or adversarial augmentation during training to achieve robustness. However, in practical zero-shot inference, such methods remain vulnerable to unseen adversarial structures because of static defenses and prohibitive retraining costs. We propose Test-time gRaph recAlibration for enhancing robust zero-shot inferenCE (TRACE). TRACE selectively learns a structural anti-attack directly on noisy graphs during inference, neutralizing adversarial perturbations while preserving clean-graph performance. Specifically, TRACE introduces a non-parametric diagnostic metric based on smoothed spectral entropy to quantify structural-semantic misalignment induced by adversarial attacks, providing an adaptive recalibration trigger. Furthermore, a uniformity-guided objective leverages semantic anchors from pretrained text encoders to guide the distorted graph back to the clean manifold. To ensure efficiency for sparse graph encoders, a first-order gradient-based edge-flipping strategy reconstructs the optimal graph structure directly in the discrete domain. Extensive experiments across benchmark datasets and graph attacks demonstrate TRACE's superiority over state-of-the-art baselines.

## 🖼️ Framework

![TRACE framework](https://github.com/user-attachments/assets/fe056bc5-2528-4dbc-b775-793631224557)

## 🧩 Toy Example

![Toy example](https://github.com/user-attachments/assets/fdb6dd26-0a2f-4124-bb4f-b217311f72b7)

## 🔧 Setup

### Environment

Use Python 3.10 and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

### Data preparation

Download the TRACE resources from https://drive.google.com/drive/folders/1t8mWROrO6Yu1vzwVGZpMTJyRkGlpae2Z.

Place the downloaded `data/` and `cache/` directories in the repository root, next to `evaluate.py`. The resources include all ten datasets and the MiniLM encoder and tokenizer (`sentence-transformers/all-MiniLM-L6-v2`).

Google Drive provides two pretrained checkpoints in `cache/checkpoints/`:

- `graphclip.pt` is the [GraphCLIP](https://github.com/ZhuYun97/GraphCLIP) checkpoint used by default in TRACE evaluation.
- `DCGFM_graphclip.pt` contains weights produced by the separate DCGFM model described in *Advancing Graph Foundation Models: A Data-Centric Perspective* (Li et al., KDD 2025). We trained this checkpoint in approximately four hours on four NVIDIA A800 GPUs using the authors' publicly released code. Please cite that work if you use this checkpoint:

  ```bibtex
  @inproceedings{li2025advancing,
    title={Advancing graph foundation models: A data-centric perspective},
    author={Li, Yuhan and Wang, Yuyao and Tang, Jianheng and Chang, Heng and Ren, Yuxiang and Li, Jia},
    booktitle={Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 2},
    pages={1635--1646},
    year={2025}
  }
  ```

Once the dependencies are installed, evaluation works offline.

## 🚀 Run
The main evaluation program is `evaluate.py`. Use the following commands for a clean graph, an attacked graph, or the full suite:


```bash
# Clean graph
python evaluate.py --dataset cora

# PRBCD with a 20% perturbation budget
python evaluate.py --dataset citeseer --attack PRBCD --ratio 0.2

# Preview the 50 evaluations, then run them
python scripts/run_suite.py all --dry-run
python scripts/run_suite.py all
```

Replace `all` with a dataset name, `clean`, `PGD`, `PRBCD`, or `heterophily` to run a subset.
Use `--seeds 0 --limit 8` for a quick check. The default seeds are 0 through 4.

Each JSON file in `results/` records the settings and accuracy per seed and iteration.
Iteration 0 is the GraphCLIP baseline. The last iteration is the TRACE result.

## 📊 Datasets

| Datasets | Available graphs |
| --- | --- |
| Cora, CiteSeer, WikiCS, History, Children | Clean, PGD and PRBCD at 10%, 20%, 30% and 40% |
| Texas, Cornell, Washington, Wisconsin, Actor | Clean only |

[Dataset settings](configs/datasets.json) apply across all conditions for each dataset.
Use `python evaluate.py --dataset actor --show-config` to inspect them.
The [TRACE implementation](utils/anti_attack.py) uses the same update rule for all ten datasets.

## 📰 Updates

2026-12-17: Organized the setup, data preparation, and evaluation instructions and added the figures.

## 📚 Reference

TRACE uses GraphCLIP as its backbone. See [GraphCLIP: Enhancing Transferability in Graph Foundation Models for Text-Attributed Graphs](https://doi.org/10.1145/3696410.3714801).

### TRACE citation

```bibtex
@inproceedings{
chen2026test,
title={Test-Time Graph Recalibration: Enhancing Robust Zero-Shot Inference for Graph Foundation Models},
author={Chen, Chunchun and Luo, Zhen and Wei, Xing and Zhang, Yuxing and Cao, Xiaofeng and Fan, Rui and Singh, Ambuj  and Ye, Wei},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026}
}
```

## Acknowledgement

We thank the authors of [GraphCLIP](https://github.com/ZhuYun97/GraphCLIP) for making their work available. Please consider citing their paper:

```bibtex
@inproceedings{zhu2025graphclip,
  title={Graphclip: Enhancing transferability in graph foundation models for text-attributed graphs},
  author={Zhu, Yun and Shi, Haizhou and Wang, Xiaotang and Liu, Yongchao and Wang, Yaoke and Peng, Boci and Hong, Chuntao and Tang, Siliang},
  booktitle={Proceedings of the ACM on Web Conference 2025},
  pages={2183--2197},
  year={2025}
}
```
