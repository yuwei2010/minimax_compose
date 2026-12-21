import os
import warnings
# Must be set before importing diffusers/huggingface_hub, which read them at import time.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
# Reduce allocator fragmentation and avoid 130 MiB allocation failures near full capacity.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore")

import torch
import soundfile as sf
from pathlib import Path
from diffusers import ComponentsManager, ModularPipeline
from diffusers.hooks import apply_group_offloading

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=str, help="Path to the prompt file")
    parser.add_argument("output", type=str, help="Path to the output audio file")
    parser.add_argument('--lyrics', type=str, default=None, help="Path to the lyrics file")
    parser.add_argument('--low_vram', action='store_true', help="Enable low VRAM mode")
    parser.add_argument('--device', type=str, default="cuda", help="Device to run the model on")
    parser.add_argument('--seed', type=int, default=7, help="Random seed for reproducibility")
    parser.add_argument('--duration', type=float, default=60.0, help="Duration of the generated audio in seconds")
    args = parser.parse_args()

    if args.low_vram:
        manager = ComponentsManager()
        manager.enable_auto_cpu_offload(device=args.device)
        pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-Music3", components_manager=manager)
        pipe.load_components(dtype=torch.bfloat16, local_files_only=True)
        apply_group_offloading(
            pipe.language_model, onload_device=torch.device(args.device), offload_type="leaf_level", use_stream=False
        )
    else:
        pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-Music3")
        # local_files_only is required offline: otherwise diffusers queries the Hub API for sharded
        # checkpoints (e.g. the transformer), fails, and load_components silently leaves it as None.
        pipe.load_components(dtype=torch.bfloat16, local_files_only=True)
        pipe.to(args.device)

    if args.lyrics is not None:
        with open(args.lyrics, "r", encoding="utf-8") as f:
            lyrics = f.read()
    else:
        # The pipeline requires non-empty lyrics; a tag-only string requests an instrumental track.
        # lyrics = "[intro]\n[instrumental]\n[instrumental]\n[outro]"
        lyrics = "[instrumental]"

    with open(args.input, "r", encoding="utf-8") as f:
        prompt = f.read() 

    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()

    audio = pipe(
        prompt=prompt,
        lyrics=lyrics,
        audio_duration=args.duration,
        generator=torch.Generator(args.device).manual_seed(args.seed),
        output="audios",
    )[0]

    # audio is a NumPy array shaped (channels, samples); soundfile expects (samples, channels)
    sf.write(args.output, audio.T, pipe.sampling_rate)  


if __name__ == "__main__":
    main()
