from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="speechbrain/sepformer-wsj02mix",
    local_dir="pretrained_models/sepformer-wsj02mix",
    local_dir_use_symlinks=False   # ✅ force copy, no symlinks
)
