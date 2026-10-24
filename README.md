# FindYourPhoto

Search a large, badly named photo archive with one English sentence. The project fine-tunes and evaluates image–text dual encoders (CLIP, SigLIP 2) for text-to-image retrieval on personal-style photos, and ships the result as an offline local app.

Deep Learning final project (COMP6826001).

## Layout

```
src/         shared code used by every notebook
notebooks/   one notebook per stage, run on Google Colab
configs/     one YAML per training run (baseline and experiments)
app/         offline search app and user-study mode (runs on a laptop)
docs/        user-study protocol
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
| `06_error_analysis` | any (GPU faster) | Query slices, colour-word check, paired bootstrap, failure audit pages for manual tagging |
| `07_user_study_analysis` | L4 GPU | Search vs browsing, questionnaire, memory queries re-ranked by four models, query wording vs captions |

Run them in order. Each notebook reads only what earlier notebooks saved to Drive.

## Data

- **Flickr30k** (Karpathy split): training, validation and test.
- **COCO val2014**: the Karpathy `restval` images serve as ArchiveSim distractors, and the Karpathy `test` images are used for the forgetting check. Only used for evaluation.
- **ArchiveSim**: the 1,000 Flickr30k test images plus COCO distractors in nested galleries of 1k, 5k, 10k, 20k and 30k images, with 200 targets given 3 synthetic burst shots each.

Both datasets are for research and non-commercial use.

## Run the app on your laptop

Everything runs offline once installed: no internet, no Colab. On an Apple Silicon Mac the app uses the built-in GPU (MPS) when it can and falls back to the CPU otherwise.

### macOS (Apple Silicon)

1. **Python:** install Python 3.12 from [python.org](https://www.python.org/downloads/macos/) (or `brew install python@3.12`).
2. **Code:** on GitHub, open this repository → **Code → Download ZIP**, and unzip it (or `git clone` it if you have git set up with access to the repository).
3. **Install**, in Terminal, inside the repository folder:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install torch torchvision
   pip install -r app/requirements.txt
   pip install pillow-heif
   ```
   (`pillow-heif` lets the app read iPhone HEIC photos.)
4. **Models and study gallery:** download `models.zip` and `study_gallery.zip` from `MyDrive/FindYourPhoto/deploy/` and unzip both inside the repository folder, so that `models/accurate`, `models/fast` and `study_gallery/` sit next to `app/`.
5. **Start:**
   ```
   source .venv/bin/activate   # once per new Terminal window
   python -m app.main --models models
   ```
   A browser tab opens. To get a folder's path in Finder, select the folder and press **Option-Command-C**, then paste it into the app.

### Windows or Linux

Same steps, but install the CPU build of PyTorch with
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
and activate the environment with `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (Linux).

### Using it

Paste a folder path, pick a model (**Accurate** = fine-tuned SigLIP 2, **Fast** = fine-tuned CLIP B/32), press **Open folder**, then describe a photo. A status panel shows each step (loading the model, looking for photos, checking for changes, indexing) with a progress bar, speed and time left, and **Pause indexing** stops safely so the next **Open folder** continues where it left off. The first visit embeds every photo; the index is saved in a hidden `.findyourphoto` folder inside the photo folder, so later visits only process new or changed photos, and copying the folder elsewhere keeps the index. The study gallery comes pre-indexed. Add `--device cpu` to force the CPU.

### Speed measurement for the report (plan §11.3)

```
python -m app.benchmark --models models --photos study_gallery --n 200
```
It times both models on the CPU and, on a Mac, on the Apple GPU, and saves `benchmark.json`.

## User study (plan §12)

The study runs on the experimenter's laptop with the 10k study gallery. Download `study_gallery_key.csv` from `MyDrive/FindYourPhoto/data/meta/` into the repository folder (it says which photos are the targets, so keep it away from participants), then:
```
python -m app.study --models models --gallery study_gallery --key study_gallery_key.csv
```
Each participant gets a practice round, 6 search rounds and 2 browsing rounds, then a short questionnaire; everything is saved in `study_logs/`. The full procedure, consent text and script are in [docs/user_study.md](docs/user_study.md). Afterwards copy `study_logs` to `MyDrive/FindYourPhoto/results/user_study/logs/` and run notebook 07.
