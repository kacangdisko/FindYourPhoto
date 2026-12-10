# FindYourPhoto

Search a large, badly named photo archive with one English sentence. The project fine-tunes and evaluates image–text dual encoders (CLIP, SigLIP 2) for text-to-image retrieval on personal-style photos, and ships the result as an offline local app.

Deep Learning final project (COMP6826001).

## Quick Start (No Terminal Needed)

[![Download for macOS](https://img.shields.io/badge/Download_for_macOS-111111?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/kacangdisko/FindYourPhoto/releases/latest/download/FindYourPhoto-App.zip)
[![Download for Windows](https://img.shields.io/badge/Download_for_Windows-0078D4?style=for-the-badge&logo=windows&logoColor=white)](https://github.com/kacangdisko/FindYourPhoto/releases/latest/download/FindYourPhoto-App.zip)

1. Click your platform button above to download `FindYourPhoto-App.zip`, then unzip it anywhere on your computer.
2. Open the unzipped `FindYourPhoto` folder and launch the app:
   - **macOS:** Double-click **`Start FindYourPhoto (Mac).command`** (on the very first launch, right-click the file and choose **Open** if macOS asks to confirm).
   - **Windows:** Double-click **`Start FindYourPhoto (Windows).bat`** (if Windows SmartScreen appears on the first launch, click **More info** then **Run anyway**).

The first launch automatically sets up Python, installs required libraries, and downloads the photo search models (~1 GB) from [GitHub Releases](https://github.com/kacangdisko/FindYourPhoto/releases/latest). After that, double-clicking opens FindYourPhoto in seconds and everything runs completely offline on your computer.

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

For most users, see **Quick Start (No Terminal Needed)** above and simply double-click `Start FindYourPhoto (Mac).command` or `Start FindYourPhoto (Windows).bat`.

### Manual setup (macOS, Windows, or Linux)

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
   (`pillow-heif` lets the app read iPhone HEIC photos. On Windows or Linux without CUDA, install CPU PyTorch with `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` and activate with `.venv\Scripts\activate` on Windows.)
4. **Models and study gallery:** download `models.zip` (from [GitHub Releases](https://github.com/kacangdisko/FindYourPhoto/releases/latest) or `MyDrive/FindYourPhoto/deploy/`) and unzip it inside the repository folder so that `models/accurate` and `models/fast` sit next to `app/`.
5. **Start:**
   ```
   source .venv/bin/activate   # once per new Terminal window
   python -m app.launcher
   ```
   A browser tab opens automatically.

### Using it

Click **Choose folder…** to pick a photo folder from Finder or File Explorer (it opens and scans automatically), choose **Best accuracy** or **Faster setup**, then describe the photo you are looking for. Use the **Photos to show** buttons (`10`, `20`, `30`, `50`) above the gallery to adjust how many matches appear, and click any photo to find similar ones or open it in Finder / File Explorer. The first scan prepares every photo once and saves progress in a hidden `.findyourphoto` folder inside your photo folder, so later visits only scan new or changed photos. Add `--device cpu` when running `python -m app.main --models models --device cpu` to force the CPU.

### Publishing a clean release on GitHub (maintainer step)

To update the one-click download package on GitHub Releases:

1. Build the clean end-user app bundle: `python -m app.pack_release` (creates `FindYourPhoto-App.zip`, ~32 KB).
2. If models changed, zip your local `models/` folder: `zip -r models.zip models`.
3. On GitHub, open **Releases → Draft a new release** (or edit your latest release), attach both `FindYourPhoto-App.zip` and `models.zip` in the **Attach binaries** box, and publish.
4. Both launchers automatically fetch `models.zip` from `releases/latest/download/models.zip` whenever `models/` is not yet present.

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
