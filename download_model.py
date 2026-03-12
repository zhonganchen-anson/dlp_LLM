from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="urchade/gliner_multi_pii-v1",
    local_dir="./models/gliner_pii",
    local_dir_use_symlinks=False
)

print("GLiNER model downloaded.")