import os
import torch
import numpy as np
from gguf_connector.tph import get_hf_cache_hub_path
from gguf_connector.quant3 import convert_gguf_to_safetensors
from gguf_connector.quant4 import add_metadata_to_safetensors
from yvoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from yvoice.processor.vibevoice_processor import VibeVoiceProcessor

MODEL_ID = "callgg/vibevoice-bf16"
GHASH = "53a915ae1a937cde20531290877f23aee39a7cc21786ff3a783158ac443ae74d"

def prepare_model(gguf_filename="vibevoice-1.5b-q2_k.gguf"):
    if not os.path.exists(gguf_filename):
        raise FileNotFoundError(f"GGUF model file '{gguf_filename}' not found. Please place it in the current directory.")
        
    model_path = get_hf_cache_hub_path('callgg', 'vibevoice-bf16', GHASH)
    use_bf16 = torch.cuda.is_available()
    
    if os.path.exists(model_path):
        print("Model is already dequantized and cached.")
        return
        
    print(f"Dequantizing GGUF model: {gguf_filename}...")
    # Ensure the parent directory for the safetensors file exists
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    convert_gguf_to_safetensors(gguf_filename, model_path, use_bf16)
    add_metadata_to_safetensors(model_path, {'format': 'pt'})

def generate_conversation_audio(conversation, voice_references, output_path="output.wav"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    
    print(f"Loading VibeVoice model on {device}...")
    model = VibeVoiceForConditionalGenerationInference.from_pretrained(
        MODEL_ID, dtype=dtype, device_map=device
    )
    processor = VibeVoiceProcessor.from_pretrained(MODEL_ID)
    
    generated_segments = []
    sr = processor.audio_processor.sampling_rate
    
    print("Generating speech audio for each turn in the conversation...")
    for idx, turn in enumerate(conversation):
        speaker = turn["speaker"]
        text = turn["text"]
        ref_voice = voice_references.get(speaker)
        
        if not ref_voice or not os.path.exists(ref_voice):
            raise FileNotFoundError(f"Reference voice sample for '{speaker}' not found at: '{ref_voice}'")
            
        print(f"Turn {idx + 1}: [{speaker}] saying '{text}' using reference '{ref_voice}'...")
        
        inputs = processor(
            text=[text],
            voice_samples=[[ref_voice]],
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        
        output = model.generate(
            **inputs,
            tokenizer=processor.tokenizer,
            cfg_scale=1.3,
            max_new_tokens=None,
        )
        
        generated_speech = output.speech_outputs[0]
        if isinstance(generated_speech, torch.Tensor):
            generated_speech = generated_speech.cpu().numpy()
            
        generated_segments.append(generated_speech)
        
    # Concatenate all dialogue audio segments
    full_conversation_audio = np.concatenate(generated_segments)
    
    # Save the merged audio file
    print(f"Saving final combined audio to {output_path}...")
    processor.save_audio(full_conversation_audio, output_path, sampling_rate=sr)
    print(f"Conversation dialogue audio generated successfully at: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    # 1. Prepare and dequantize the GGUF model
    prepare_model("vibevoice-1.5b-q2_k.gguf")
    
    # 2. Define the conversation dialogue list
    conversation = [
        {"speaker": "Speaker 1", "text": "Hey, why you folks always act together like a wolf pack?"},
        {"speaker": "Speaker 2", "text": "Oh, really? We just hang out for good food and share the bills."},
        {"speaker": "Speaker 1", "text": "Wow. Amazing. A pig pack then!"},
        {"speaker": "Speaker 2", "text": "You must be the smartest joke maker in this universe."}
    ]
    
    # 3. Reference voice samples for each speaker (using sample_output.wav as self-contained reference)
    voice_references = {
        "Speaker 1": "sample_output.wav",
        "Speaker 2": "sample_output.wav"
    }
    
    # Generate the dialogue audio
    generate_conversation_audio(conversation, voice_references, "output.wav")