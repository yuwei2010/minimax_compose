import os
import torch
import soundfile as sf
from diffusers import ComponentsManager, ModularPipeline
from diffusers.hooks import apply_group_offloading

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# # Option 1: Load the pipeline normally and move it to CUDA
# pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-Music3")
# pipe.load_components(dtype=torch.bfloat16)
# pipe.to("cuda")

# #Option 2: Use a ComponentsManager to enable automatic CPU offloading for memory efficiency on limited VRAM setups
manager = ComponentsManager()
manager.enable_auto_cpu_offload(device="cuda")
pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-Music3", components_manager=manager)
pipe.load_components(dtype=torch.bfloat16)

# Only needed below ~22 GB of VRAM — slower, but fits in 8 GB.
apply_group_offloading(
    pipe.language_model, onload_device=torch.device("cuda"), offload_type="leaf_level", use_stream=False
)

lyrics = """[verse]
Morning light filtering through the pine
Every quiet street is yours and mine
[chorus]
Softly the world begins to breathe"""

prompt = (
    "Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate, building gently into the chorus. "
    "Vocals: soft female lead, close and breathy, light stacked harmonies in the chorus. "
    "Arrangement: fingerpicked guitar and soft piano; brushed drums and upright bass enter in the chorus."
)

audio = pipe(
    prompt=prompt,
    lyrics=lyrics,
    audio_duration=60.0,
    generator=torch.Generator("cuda").manual_seed(7),
    output="audios",
)[0]

# audio is a NumPy array shaped (channels, samples); soundfile expects (samples, channels)
sf.write("song.wav", audio.T, pipe.sampling_rate)