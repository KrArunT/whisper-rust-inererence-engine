uv run benchmark_without_hf_pipeline.py \
  --audio_dir audio \
  --onnx_dir whisper-base-with-past \
  --model_id openai/whisper-base \
  --language en --task transcribe \
  --max_new_tokens 128 \
  --write_txt
