from pyannote.audio import Pipeline
from pydub import AudioSegment
from speechbrain.inference.separation import SepformerSeparation as separator
import torchaudio
import torch
import os

def convert_from_webm_to_wav(input_file: str, output_file: str = None) -> str:
    print(f"🔄 Converting {input_file} to WAV format...")
    if output_file is None:
        base_name = input_file.rsplit('.', 1)[0]
        output_file = f"{base_name}-wav.wav"
    try:
        audio = AudioSegment.from_file(input_file, format="webm")
        audio.export(output_file, format="wav")
        print(f"✅ Conversion complete: {input_file} → {output_file}")
        return output_file
    except Exception as e:
        print(f"❌ Error in conversion: {e}")
        raise


def separate_audio(input_path, output_folder="separated_sources", sample_rate=8000):
  
    # Load the Sepformer model
    model = separator.from_hparams(source="speechbrain/sepformer- wsj02mix", savedir='pretrained_models/sepformer-wsj02mix')
    # Separate the sources
    est_sources = model.separate_file(path=input_path)  # [batch, time, num_speakers]
    # Prepare output
    os.makedirs(output_folder, exist_ok=True)
    outfiles = []
    for i in range(est_sources.shape[2]):
        source = est_sources[:, :, i].detach().cpu().squeeze()
        outfile = os.path.join(output_folder, f"source_{i+1}.wav")
        torchaudio.save(outfile, source.unsqueeze(0), sample_rate)
        outfiles.append(outfile)
        print(f"Saved separated source {i+1}: {outfile}")
    return outfiles



import torch
import soundfile as sf
import resampy
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor

def load_model(model_id="Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(model_id).to(device)
    return model, feature_extractor, device

def predict_deepfake(audio_path: str, model, feature_extractor, device):
    audio, sr = sf.read(audio_path)
    if sr != feature_extractor.sampling_rate:
        audio = resampy.resample(audio, sr, feature_extractor.sampling_rate)
        sr = feature_extractor.sampling_rate
    inputs = feature_extractor(audio, sampling_rate=sr, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    label_map = model.config.id2label
    pred_label = label_map[probs.argmax()]
    return pred_label, {label_map[i]: float(p) for i, p in enumerate(probs)}

# Example usage
model, feature_extractor, device = load_model()



input_webm = "audio4.webm"

    # Convert from webm to wav
converted_file = convert_from_webm_to_wav(input_webm)

   # Print diarization segments

    # Optionally, separate audio (uncomment if needed)
separated_files = separate_audio(converted_file)



