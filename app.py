import os
import torch
import uvicorn
import warnings
import torchaudio
import soundfile as sf
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from pydub import AudioSegment
from speechbrain.inference import SepformerSeparation as separator
from transformers import Wav2Vec2FeatureExtractor,Wav2Vec2ForSequenceClassification
warnings.filterwarnings("ignore")

app = FastAPI()

# Load the Sepformer model (CPU)
sepformer = separator.from_hparams(
    source="pretrained_models/sepformer-wsj02mix",
    savedir="pretrained_models/sepformer-wsj02mix",
    run_opts={"device": "cpu"}
)

# Convert uploaded WebM files to WAV
def convert_from_webm_to_wav(input_file: str, output_file: str = None) -> str:
    if output_file is None:
        base_name = input_file.rsplit(".", 1)[0]
        output_file = f"{base_name}.wav"
    audio = AudioSegment.from_file(input_file, format="webm")
    if len(audio) == 0:
        raise ValueError("No audio track found in uploaded file")
    audio.export(output_file, format="wav")
    return output_file

# Separate speakers using Sepformer
def separate_speakers(audio_file: str, output_dir: str = "outputs"):
    os.makedirs(output_dir, exist_ok=True)
    est_sources = sepformer.separate_file(path=audio_file)
    speaker_files = []

    # Sepformer output has shape [channels, samples, speakers]
    # Save each speaker at 16 kHz (default for Sepformer)
    for i in range(est_sources.shape[2]):
        spk = est_sources[:, :, i].detach().cpu().squeeze()
        out_path = os.path.join(output_dir, f"speaker{i+1}.wav")
        torchaudio.save(out_path, spk.unsqueeze(0), 16000)  # fixed sample rate
        speaker_files.append(out_path)

    return speaker_files


def load_model(model_id="Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(model_id).to(device)
    return model, feature_extractor, device

model, feature_extractor, device = load_model()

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



# FastAPI endpoint
@app.post("/separate")
async def separate(file: UploadFile = File(...)):
    try:
        os.makedirs("uploads", exist_ok=True)
        input_path = os.path.join("uploads", file.filename)
        with open(input_path, "wb") as f:
            f.write(await file.read())

        print("fileNakme :", input_path)

        wav_path = convert_from_webm_to_wav(input_path)
        speaker_files = separate_speakers(wav_path)
        

        deep_fake_results=[]

        for spk_file in speaker_files :
            label,probs=predict_deepfake(spk_file,model,feature_extractor,device)
            percet_probs={k : round(v*100,2) for k, v in probs.items()}
            deep_fake_results.append({
                "label" : label,
                "probs" : percet_probs
            })

        return JSONResponse({
            "status": "success",
            "message": "Speakers separated successfully",
            "files": speaker_files,
            "deep_fake_results":deep_fake_results
        })
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)})

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
