# FindYourPhoto

Search a large, badly named photo archive with one English sentence. The project fine-tunes and evaluates image–text dual encoders (CLIP, SigLIP 2) for text-to-image retrieval on personal-style photos, and ships the result as an offline local app.

Deep Learning final project (COMP6826001).

## Layout

```
src/         shared code used by every notebook
notebooks/   one notebook per stage, run on Google Colab
configs/     one YAML per training run (baseline and experiments)
app/         offline search app (runs on a laptop CPU)
```

Data, checkpoints and results live on Google Drive under `MyDrive/FindYourPhoto/`. Git holds code only.

## Colab setup

1. Create a GitHub fine-grained token with read access to this repo.
2. In Colab, open the key icon (Secrets) and add it as `GH_TOKEN`, with notebook access enabled.
3. Open a notebook from GitHub (**File → Open notebook → GitHub**) and run the first cell. It clones or updates the repo, installs requirements and mounts Drive.

## Notebooks

| Notebook | Runtime | Purpose |
|---|---|---|
| `01_data_prep` | CPU | Download Flickr30k and COCO val2014, clean, deduplicate, resize, build ArchiveSim and the user-study gallery |
| `02_eval_zero_shot` | L4 GPU | Zero-shot references (R0 CLIP B/32, CLIP B/16, SigLIP 2) through the full evaluation suite |
| `03_scratch` | L4 GPU | From-scratch reference R1 (ResNet-18 + small Transformer) |
| `04_finetune` | L4 GPU | Baseline and experiments E1–E6 from `configs/`, with a pilot mode for timing |
| `05_export_and_index` | L4 GPU | Export the final and fast models for the app, pre-index the user-study gallery, pack both for download |

Run them in order. Each notebook reads only what earlier notebooks saved to Drive.

## Data

- **Flickr30k** (Karpathy split): training, validation and test.
- **COCO val2014**: the Karpathy `restval` images serve as ArchiveSim distractors, and the Karpathy `test` images are used for the forgetting check. Only used for evaluation.
- **ArchiveSim**: the 1,000 Flickr30k test images plus COCO distractors in nested galleries of 1k, 5k, 10k, 20k and 30k images, with 200 targets given 3 synthetic burst shots each.

Both datasets are for research and non-commercial use.

## Run the app on your laptop

Everything runs offline on the CPU; no GPU or internet is needed after installation.

1. Install Python 3.10–3.13, then, in a terminal inside this repository:
   ```
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r app/requirements.txt
   ```
2. Download `models.zip` (and, for the user study, `study_gallery.zip`) from `MyDrive/FindYourPhoto/deploy/` and unzip them into the repository folder, so that `models/accurate` and `models/fast` exist.
3. Start the app:
   ```
   python -m app.main --models models
   ```
   A browser tab opens. Paste a folder path, choose a model, press **Open and index**, then type a description.

The first time a folder is opened, every photo is embedded (about 36 minutes per 10,000 photos with the accurate model on a modest laptop, roughly 2.5× less with the fast one). The index is saved in a hidden `.findyourphoto` folder inside the photo folder, so later visits only process new or changed photos. The study gallery comes pre-indexed.

To measure this laptop's speed for the report (plan §11.3):
```
python -m app.benchmark --models models --photos study_gallery --n 200
```
