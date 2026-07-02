# VibeVoice Local Audio Generator

VibeVoice is a high-performance local AI interface designed to generate expressive, multi-speaker dialogue audio directly from local text conversation lists. It supports running native VibeVoice speech synthesis via `gguf-connector` or generating programmatic audio output from a python script.

---

## 🛠️ Tech Stack

- **Core**: Python 3.10+
- **Speech Synthesis Backend**: `gguf-connector` / `yvoice` (Model: `vibevoice-1.5b-q2_k.gguf`)
- **Audio Output**: Playable `.wav` (PCM 16-bit, Stereo/Mono)

---

## 🚀 Setup & Installation

1. **Clone the Repository**:

   ```powershell
   git clone https://github.com/yahyazoom17/vibevoice-podcast-tts.git
   cd vibevoice-podcast-tts
   ```

2. **Install Dependencies**:

   ```powershell
   uv sync
   ```

   if using pip, then:

   ```powershell
   pip install gguf-connector yvoice dequantor torch gradio numpy
   ```

3. **Download the GGUF Model Weight**:
   Download the `vibevoice-1.5b-q2_k.gguf` file and place it in the root folder of this project:
   - **Download link**: [vibevoice-1.5b-q2_k.gguf (Hugging Face)](https://huggingface.co/gguf-org/vibevoice-gguf/blob/main/vibevoice-1.5b-q2_k.gguf)

---

## 🏃 Running Native VibeVoice GGUF

To execute neural speaker cloning and speech synthesis using your local `vibevoice-1.5b-q2_k.gguf` model, follow these instructions:

### Option A: Programmatic Execution (`app.py`)

Run the programmatic speech synthesis pipeline:

```powershell
python app.py
```

This script will dequantize the GGUF weights locally, load the VibeVoice network, parse the conversation dialogue list, perform multi-speaker synthesis, and save the merged output to `output.wav`.

### Option B: Interactive Gradio Web UI (`ggc`)

Launch the interactive web interface:

```powershell
ggc v6
```

Select the model option corresponding to `vibevoice-1.5b-q2_k.gguf`. Once running, navigate to `http://127.0.0.1:7860` in your browser. Upload voice references (e.g., `sample_output.wav`) for voice cloning, input your dialogue script, and click **Generate Speech 🎵**.

---

## 📂 File Architecture

- `vibevoice-1.5b-q2_k.gguf` 🧠 - The local quantized speech synthesis model weights (must be downloaded separately).
- `app.py` 🐍 - Programmatic dialogue generator using the VibeVoice model.
- `sample_output.wav` 🎵 - Pre-generated sample dialogue wav matching the exact conversational text in `app.py`.

---

## 🌟 Key Use Cases

1.  **Multi-Speaker Podcasts**: Generate expressive narrative dialogue sequences.
2.  **Voice Cloning Prototyping**: Test neural voice synthesis using speaker references.
3.  **Local Audio Book Creation**: Convert text documents into spoken speech offline.
4.  **Local Game Dialogue**: Synthesize distinct voice lines for local gameplay testing.
5.  **Offline Audio Reports**: Convert textual digests into downloadable wav files.

---

## 🔮 Future Features

1.  **Interactive Voice Cloning CLI**: Build a CLI wrapper that allows passing reference voice file arguments directly.
2.  **Speech Rate Adjustment**: Implement pitch and pacing control.
3.  **Spatial Stereo Rendering**: Separate speakers to left/right audio channels.
4.  **Automatic Subtitles**: Output SRT file synchronized with the audio.
5.  **Streaming Playback**: Play generated voice audio segments in real-time.

---

## 🏷️ Keywords

`VibeVoice` `Text-to-Speech` `TTS` `GGUF` `Voice Cloning` `Local TTS` `AI Podcast` `Speech Synthesis` `gguf-connector` `yvoice` `Ollama` `DeepSeek` `Llama`

---

<div align="center">
  <h3>Made with ❤️ by Yahya</h3>
</div>
