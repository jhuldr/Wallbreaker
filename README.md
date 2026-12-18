<!-- # Wallbreaker -->

<h1 align="center">
<img src="assets/icon.png" width="36" alt="PDF logo" style="vertical-align: middle;"> [ICLR 2027 Accepted] Wallbreaker
<br><sub>Breaking the Vision-Imagery Barrier through Cortical Hierarchy-Driven Neural Decoding</sub>
</h1>

<!-- <p align="center">
  <!-- <strong> [ICLR 2027 Accepted] </strong> -->
  <!-- <br> -->
  <!-- <strong>Breaking the Vision-Imagery Barrier through Cortical Hierarchy-Driven Neural Decoding</strong>
</p> -->


<p align="center">
  <a href="https://openreview.net/pdf?id=6kMvoKMrX3">OpenReview Link</a>
</p>


<p align="center">
<b align="center">Jun Wang</b>, <b align="center">Xingzu Zhan</b> and <b align="center">Peirong Liu</b>
</p>

<p align="center">
Department of Electrical and Computer Engineering,<br/>
Data Science and AI Institute,<br/>
Johns Hopkins University
</p>

<p align="center">
Contact: {jwang674, pliu53}@jh.edu
</p>

This repository contains the official implementation of our **ICLR 2027** paper **Wallbreaker**. Wallbreaker is a cortical hierarchy-driven neural decoding framework that investigates how hierarchical cortical representations can improve the reconstruction of visual information from brain activity.

<p align="center">
<img src="assets/wallbreaker.png" width="760" alt="overview">
<br>
  <em>
  <strong>Fig. 1. Hierarchical variability in neural representations.</strong> (a) Distribution-level hierarchy shift. Vision and imagery rely on different brain processing mechanisms; vision is primarily bottom-up, while imagery is more top-down. This induces systematic distribution shifts in fMRI representations across early, mid-level, and high-level visual cortex. (b) Stimulus-level hierarchy preference. Neural responses show stimulus-dependent sensitivity across hierarchy levels, reflecting varying reliance on structural versus semantic representations.
  </em>
</p>


The framework organizes neural decoding around two key components:

1. **Hierarchy degradation**: models the degradation of visual information across cortical hierarchy levels, providing a structured basis for hierarchy-aware neural decoding.
2. **Hierarchy preference estimation**: estimates hierarchy-dependent preferences and uses them to guide the decoding process.

The released implementation provides training, testing, and evaluation pipelines for experiments on the Natural Scenes Dataset (NSD).

## Method Overview

Wallbreaker studies the relationship between hierarchical cortical representations and visual reconstruction. Given fMRI responses, the framework uses cortical hierarchy information to guide neural decoding, with dedicated pipelines for hierarchy degradation and hierarchy preference estimation.

The implementation supports training and evaluating the hierarchy-aware decoding models, as well as testing reconstruction results under the vision mode.

## Repository Hierarchy

```text
Wallbreaker/
├── README.md
├── requirements.txt
├── run_hierarchy_degradation.sh
├── run_hierarchy_preference_estimation.sh
└── src/
    ├── hierarchy_pipeline_roi.py
    ├── train_hierarchy_preference_decoder.py
    ├── StableCascade/
    │   └── ...                 # StableCascade runtime modules
    └── vdvae/
        └── ...                 # VDVAE runtime modules and weights
```

The main entry point for hierarchy-aware training, testing, and evaluation is `src/hierarchy_pipeline_roi.py`. The hierarchy preference estimation and decoder training logic is implemented in `src/train_hierarchy_preference_decoder.py`.

The two shell scripts provide convenient launchers for the corresponding training stages.

## Installation

Create and activate a conda environment named `fmri`, then install the dependencies:

```bash
conda create -n fmri python=3.10 -y
conda activate fmri
pip install -r requirements.txt
```

## Data

The main experiments use the **Natural Scenes Dataset (NSD)**.

- Official website: [Natural Scenes Dataset](https://naturalscenesdataset.org/)

Prepare the local data paths expected by the launch scripts:

```text
/path/to/mindeyev2
/path/to/nsd-imagery
```

The corresponding data include:

- **NSD / voxel data**: neural responses and associated subject data.
- **NSD imagery**: visual stimuli corresponding to the neural recordings.

An optional NSD root override can be configured as:

```text
/path/to/nsd-imagery/nsddata
```

## Checkpoints

The lightweight release includes the runtime weights required by the reconstruction pipeline:

```text
src/
├── StableCascade/
│   └── modules/
│       └── cnet_modules/
│           └── inpainting/
│               └── saliency_model.pt
└── vdvae/
    ├── vdvae_shapes.pt
    ├── train_mean.pt
    └── train_std.pt
```

The PidiNet annotator checkpoint is downloaded automatically on first use:

```text
src/StableCascade/modules/cnet_modules/pidinet/ckpts/table5_pidinet.pth
```

For machines without internet access, download this checkpoint in advance and place it at the expected path before running the pipeline.

## Training

Wallbreaker provides two training stages through dedicated launch scripts.

### 1. Hierarchy Degradation

Run the following command to launch hierarchy degradation training:

```bash
bash run_hierarchy_degradation.sh
```

### 2. Hierarchy Preference Estimation

Run the following command to launch hierarchy preference estimation:

```bash
bash run_hierarchy_preference_estimation.sh
```

Both scripts activate the `fmri` conda environment and execute their corresponding Python entry points with the configured training arguments.

## Testing

Use `hierarchy_pipeline_roi.py` for inference and reconstruction testing. Specify `--run test` to execute the testing stage:

```bash
cd src
python hierarchy_pipeline_roi.py \
  --run test \
  --model_name <model_name> \
  --checkpoint_name <checkpoint_name> \
  --subj <subject_id> \
  --mode vision
```

The command accepts the model name, checkpoint name, and NSD subject ID as arguments.

For the full hierarchy-degradation configuration, refer to the arguments specified in `run_hierarchy_degradation.sh`.

## Evaluation

Evaluation is performed through the same entry point using `--run eval`:

```bash
cd src
python hierarchy_pipeline_roi.py \
  --run eval \
  --model_name <model_name> \
  --checkpoint_name <checkpoint_name> \
  --subj <subject_id> \
  --mode vision
```

You can also run testing and evaluation together in a single invocation:

```bash
cd src
python hierarchy_pipeline_roi.py \
  --run test eval \
  --model_name <model_name> \
  --checkpoint_name <checkpoint_name> \
  --subj <subject_id> \
  --mode vision
```

## Entry Points

The main public entry points are:

- `hierarchy_pipeline_roi.py`: main hierarchy-aware training, testing, and evaluation wrapper.
- `train_hierarchy_preference_decoder.py`: trains the clean teacher, hierarchy-preference estimator, and decoded student.
- `run_hierarchy_degradation.sh`: launcher for multi-subject hierarchy degradation training.
- `run_hierarchy_preference_estimation.sh`: launcher for hierarchy preference estimation training.

## Reproducing Experiments

A typical workflow for reproducing the experiments is:

1. Set up the `fmri` environment and install the required dependencies.
2. Download and prepare the NSD voxel data and corresponding imagery.
3. Update the local data paths in the launch scripts and configuration files.
4. Run hierarchy degradation training using `run_hierarchy_degradation.sh`.
5. Run hierarchy preference estimation using `run_hierarchy_preference_estimation.sh`.
6. Run testing and evaluation using `hierarchy_pipeline_roi.py`.


## Citation

If you use this code, please cite our paper accepted to ICLR 2027:

```bibtex
@inproceedings{wang2027wallbreaker,
  title={Wallbreaker: Breaking the Vision-Imagery Barrier through Cortical Hierarchy-Driven Neural Decoding},
  author={Wang, Jun and Zhan, Xingzu and Liu, Peirong},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```

## License

See `LICENSE` for licensing information.