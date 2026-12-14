import os
import torch
import soundfile as sf
from pathlib import Path
from diffusers import ComponentsManager, ModularPipeline
from diffusers.hooks import apply_group_offloading

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=str, help="Path to the prompt file")
    parser.add_argument("output", type=str, help="Path to the output audio file")
    parser.add_argument('--low_vram', action='store_true', help="Enable low VRAM mode")
    args = parser.parse_args()

    if args.low_vram:
        manager = ComponentsManager()
        manager.enable_auto_cpu_offload(device="cuda")
        pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-Music3", components_manager=manager)
        pipe.load_components(dtype=torch.bfloat16)
        apply_group_offloading(
            pipe.language_model, onload_device=torch.device("cuda"), offload_type="leaf_level", use_stream=False
        )


if __name__ == "__main__":
    main()
