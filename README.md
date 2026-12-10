# FindYourPhoto

Find any photo on your computer just by describing it in plain English. FindYourPhoto runs completely offline using local vision-language models (fine-tuned SigLIP 2 and CLIP), so your photos never leave your device.

## Download & Launch (No Terminal Needed)

[![Download for macOS](https://img.shields.io/badge/Download_for_macOS-111111?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/kacangdisko/FindYourPhoto/releases/latest/download/FindYourPhoto-App.zip)
[![Download for Windows](https://img.shields.io/badge/Download_for_Windows-0078D4?style=for-the-badge&logo=windows&logoColor=white)](https://github.com/kacangdisko/FindYourPhoto/releases/latest/download/FindYourPhoto-App.zip)

1. Click your platform button above to download `FindYourPhoto-App.zip`, then unzip it anywhere on your computer.
2. Open the unzipped `FindYourPhoto` folder and launch the app:
   - **macOS:** Double-click **`Start FindYourPhoto (Mac).command`** (on the very first launch, right-click the file and choose **Open** if macOS asks to confirm).
   - **Windows:** Double-click **`Start FindYourPhoto (Windows).bat`** (if Windows SmartScreen appears on the first launch, click **More info** then **Run anyway**).

The first launch automatically sets up Python, installs required libraries, and downloads the photo search models (~1 GB) from [GitHub Releases](https://github.com/kacangdisko/FindYourPhoto/releases/latest). After that, double-clicking opens FindYourPhoto in seconds and works completely offline.

## Features

- **Natural-language photo search:** Describe moments, objects, colors, or scenes in everyday English (for example, *"two kids playing on a beach at sunset"*).
- **Private and offline:** Everything runs locally on your computer with no cloud uploads or internet required after initial setup.
- **Fast repeat visits:** Each photo folder is scanned once and saved locally inside a hidden `.findyourphoto` folder. Future visits only scan new or updated photos, and you can pause and resume large scans anytime.
- **Find similar photos:** Click any result to find visually similar photos or reveal it directly in Finder (macOS) or File Explorer (Windows).
- **Hardware acceleration:** Uses Apple Silicon GPU (MPS) or NVIDIA GPU (CUDA) automatically when available, and falls back smoothly to CPU.
- **Wide format support:** Works with JPG, PNG, WEBP, BMP, TIFF, and iPhone HEIC photos.

## How to Use

1. Click **Choose folder…** to select any photo folder from Finder or File Explorer. Scanning starts automatically.
2. Pick a search mode: **Best accuracy** (fine-tuned SigLIP 2) or **Faster setup** (fine-tuned CLIP B/32).
3. Type a short description of the photo you are looking for and press **Enter** (or click **Search photos**).
4. Use the **Photos to show** buttons (`10`, `20`, `30`, `50`) above the gallery to adjust how many matches appear.
5. Click any photo to **Find similar photos** or **Show in Finder** / **Show in File Explorer**.

## Manual Setup (Developers & Linux)

If you prefer running directly from the source repository:

```bash
git clone https://github.com/kacangdisko/FindYourPhoto.git
cd FindYourPhoto
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision    # CPU-only: add --index-url https://download.pytorch.org/whl/cpu
pip install -r app/requirements.txt
pip install pillow-heif          # optional, for iPhone HEIC photos
python -m app.launcher
```

`python -m app.launcher` automatically downloads `models.zip` from [GitHub Releases](https://github.com/kacangdisko/FindYourPhoto/releases/latest) if `models/` is not present and opens the app in your browser. To force CPU mode, run `python -m app.main --models models --device cpu`.

## Project Structure

```text
app/         Desktop web interface, local photo index, and launchers
src/         Model wrappers, training, and evaluation modules
configs/     Training experiment configurations
notebooks/   Model training and evaluation notebooks
```
