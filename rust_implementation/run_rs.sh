cargo run --release -- \
    --audio-dir audio \
    --onnx-dir whisper-base-with-past \
    --language en \
    --task transcribe \
    --max-new-tokens 128 \
    --warmup 1 \
    --write-txt
