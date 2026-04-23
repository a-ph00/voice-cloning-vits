# How to Run This Repo on Your System

## 1. Prerequisites

- **Python 3.11** (recommended; 3.10 also works). Python 3.13 is not fully supported by some deps.
- **LJSpeech-1.1 dataset** (for training/fine-tuning): download from [LJ Speech Dataset](https://keithito.com/LJ-Speech-Dataset/) and place at `data/LJSpeech-1.1/` with the usual structure:
  - `metadata.csv`
  - `wavs/` folder with `.wav` files

## 2. Virtual Environment (already set up)

A venv was created with **Python 3.11**. To use it:

```powershell
cd f:\Voice-Cloning\voice-cloning-vits
.\venv\Scripts\Activate.ps1
```

To recreate the venv (e.g. after installing Python 3.11):

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

## 3. Install Dependencies

Install PyTorch first, then the rest (Coqui-TTS 0.27.x uses pre-built wheels on Windows so no Visual C++ Build Tools are needed):

```powershell
pip install torch torchaudio torchvision
pip install -r requirements.txt
pip install "transformers>=4.44,<5.0"
pip install "coqui-tts[codec]"
```

**eSpeak NG (for VITS):** Install so the phonemizer works, e.g. `winget install --id=eSpeak-NG.eSpeak-NG -e`. Ensure it’s on PATH (e.g. `C:\Program Files\eSpeak NG\`).

If you prefer the exact older stack (coqui-tts 0.22.x), you will need **Microsoft Visual C++ Build Tools** installed, then use a venv with Python 3.10/3.11 and the original pinned versions in `requirements.txt`.

## 4. Run the Pipeline

From the project root (`f:\Voice-Cloning\voice-cloning-vits`). So `src` imports work, set PYTHONPATH first (PowerShell):

```powershell
$env:PYTHONPATH = (Get-Location).Path
```

**Prepare dataset** (requires LJSpeech at `data/LJSpeech-1.1/`):

```powershell
python src/data/prepare_dataset.py --config src/config/config.yaml
```

**Fine-tune the model**:

```powershell
python src/models/train_model.py --config src/config/config.yaml
```

**Plot training curves**:

```powershell
python src/plot_training_curves.py --config src/config/config.yaml
```

**Run inference** (works with or without a fine-tuned checkpoint; uses base model if no checkpoint):

```powershell
python src/inference/run_inference.py --config src/config/config.yaml
```

Output audio is written to the path in `src/config/config.yaml` under `inference.output_audio_path` (default: `outputs/generated_audio/cloned_voice_output.wav`).

## 5. Config

Edit `src/config/config.yaml` to:

- Set `dataset.path` to your LJSpeech path (default: `data/LJSpeech-1.1/`).
- Set `inference.text_input` and `inference.output_audio_path` for inference.
- Set `model.restore_path` to a checkpoint path after fine-tuning.

## 6. Quick Test (inference only)

To test without the dataset or training, run inference only. It will use the pretrained VITS model and may download it on first run. Set `PYTHONPATH` to the project root so `src` imports work:

```powershell
.\venv\Scripts\Activate.ps1
$env:PYTHONPATH = (Get-Location).Path
python src/inference/run_inference.py --config src/config/config.yaml
```

Output: `outputs/generated_audio/cloned_voice_output.wav` and `outputs/generated_audio/audio_plot.png`.
