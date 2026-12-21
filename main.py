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

    # Log which GPU is actually selected: with an eGPU, PyTorch's cuda:0 can differ
    # from the GPU index reported by nvidia-smi / Task Manager.
    vram_gib = 0.0
    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        count = torch.cuda.device_count()
        names = ", ".join(
            f"cuda:{i}={torch.cuda.get_device_name(i)}" for i in range(count)
        )
        device = torch.device(args.device)
        index = torch.cuda.current_device() if device.index is None else device.index
        props = torch.cuda.get_device_properties(index)
        vram_gib = props.total_memory / 1024 ** 3
        print(
            f"[startup] cuda devices: {names}\n"
            f"[startup] using {device} -> {props.name}, "
            f"{vram_gib:.1f} GiB VRAM, "
            f"low_vram={args.low_vram}, duration={args.duration}s, seed={args.seed}",
            flush=True,
        )

    if args.low_vram:
        manager = ComponentsManager()
        manager.enable_auto_cpu_offload(device=args.device)
        pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-Music3", components_manager=manager)
        pipe.load_components(dtype=torch.bfloat16, local_files_only=True)
        # The documented low-VRAM recipe adds language-model group offloading only
        # below ~22 GB of free VRAM. Keep the LM resident on larger cards (e.g. a
        # 24 GB 3090) to avoid unnecessary per-layer CPU <-> GPU transfers.
        if vram_gib < 22.0:
            print("[startup] enabling language-model group offloading (<22 GiB VRAM)", flush=True)
            apply_group_offloading(
                pipe.language_model, onload_device=torch.device(args.device), offload_type="leaf_level", use_stream=False
            )
        else:
            print("[startup] language model stays resident; group offloading skipped", flush=True)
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
