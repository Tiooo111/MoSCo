# MoSCo: Real-time and Efficient Text-to-Motion Synthesis via Delta Training

The official implementation of the paper:

**"Real-time and Efficient Text-to-Motion Synthesis via Delta Training"**
<br>
Zhiyuan Zhang, Lingqiao Liu
<br>
*IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), 2026*

## Abstract

Generating expressive, fine-grained human motion from text remains a formidable challenge, particularly when aiming for high fidelity without incurring excessive computational cost. Existing methods often rely on complex, multi-stage pipelines with slow inference and large memory footprints, hindering real-time deployment. To address these limitations, we introduce **MoSCo**, a simple autoregressive text-to-motion framework that discretizes motion into part-level token sequences and models temporal dynamics via **Delta-based training** strategy — i.e., predicting the motion difference from the previous time step — before fusing these tokens with textual embeddings through our **Part-Aware Coordinator (PAO)** and generating the full sequence with a single, lightweight transformer decoder. MoSCo sets a new milestone in text-to-motion inference speed — achieving an AITS of just **0.002s** (vs 0.03s), over an order of magnitude faster than all prior methods — while maintaining a compact model footprint and delivering highly realistic motions (**FID 0.085**), making real-time, high-quality generation practical.

## Highlights

- 🚀 **Real-time Inference**: AITS of **0.002s**, over 10× faster than prior methods
- 🎯 **State-of-the-art Quality**: FID of **0.085** on HumanML3D
- 🧩 **Delta-based Training**: Predicts motion differences for improved temporal coherence
- 🔗 **Part-Aware Coordinator (PAO)**: Fuses part-level tokens with textual embeddings
- 💡 **Lightweight Architecture**: Single shared Transformer decoder with compact footprint

## Pipeline

1. **Stage 1: Body-Part VQ-VAE** — Tokenizes continuous motion into discrete codes for 6 body parts (Root, R_Leg, L_Leg, Backbone, R_Arm, L_Arm)
2. **Stage 2: Shared Transformer** — A single Transformer with part-specific input/output MLPs and learnable part embeddings for efficient text-conditioned motion token generation

## Getting Started

### Environment Setup

```bash
conda create -n mosco python=3.8
conda activate mosco
pip install -r requirements.txt
```

### Data Preparation

We use [HumanML3D](https://github.com/EricGuo5513/HumanML3D) and [KIT-ML](https://motion-annotation.humanoids.kit.edu/dataset/) datasets. Please follow their instructions to download and preprocess the data.

Place the processed data under `datasets/` directory.

### Pre-trained Models

Download the pre-trained evaluation models and place them under `checkpoints/`:
- `checkpoints/t2m/Comp_v6_KLD01/` for HumanML3D
- `checkpoints/kit/Comp_v6_KLD005/` for KIT-ML

Download GloVe word vectors and place them under `glove/`.

## Training

### Stage 1: Train VQ-VAE

```bash
bash scripts/train_vq.sh
```

### Stage 2: Train Transformer

```bash
bash scripts/train_trans.sh
```

## Project Structure

```
MoSCo/
├── train_vq.py          # Stage 1: VQ-VAE training
├── train_trans.py        # Stage 2: Transformer training
├── models/
│   ├── t2m_trans.py      # Shared Transformer with FuseModule
│   ├── vqvae.py          # Body-part VQ-VAE
│   ├── encdec.py         # Encoder/Decoder blocks
│   ├── resnet.py         # ResNet blocks
│   ├── quantize_cnn.py   # Quantizer
│   ├── pos_encoding.py   # Position encoding
│   ├── evaluator.py      # Evaluator model
│   ├── evaluator_wrapper.py
│   └── modules.py
├── dataset/
│   ├── dataset_VQ.py
│   ├── dataset_TM_train.py
│   ├── dataset_TM_eval.py
│   └── dataset_tokenize.py
├── options/
│   ├── option_vq.py
│   ├── option_trans.py
│   └── get_eval_option.py
├── utils/
│   ├── eval_bodypart.py
│   ├── losses.py
│   ├── utils_model.py
│   └── ...
├── visualize/
│   └── plot_3d_global.py
├── scripts/
│   ├── train_vq.sh
│   └──train_trans.sh
├── requirements.txt
└── LICENSE
```

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@inproceedings{zhang2026mosco,
  title     = {Real-time and Efficient Text-to-Motion Synthesis via Delta Training},
  author    = {Zhang, Zhiyuan and Liu, Lingqiao},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2026}
}
```

## Acknowledgements

This codebase builds upon [T2M-GPT](https://github.com/Mael-zys/T2M-GPT) and [ParCo](https://github.com/qrzou/ParCo). We thank the authors for their excellent work.

## License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.
