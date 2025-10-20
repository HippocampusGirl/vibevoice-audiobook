import re
import shutil
import zipfile
from argparse import ArgumentParser
from bdb import BdbQuit
from os import path
from pathlib import Path
from subprocess import check_call
from time import sleep
from warnings import warn
from xml.etree import ElementTree

from google import genai


def script() -> None:
    argument_parser = ArgumentParser()

    argument_parser.add_argument("--epub", type=Path, required=True)

    arguments = argument_parser.parse_args()

    client = genai.Client()

    prompt = (
        "Please convert the following content into a single speaker audiobook script. "
        'As there is only one narrator, please prefix each line with "Speaker 1:". '
        "Please use the exact wording from the content without adding any text. "
        "Please remove any HTML tags and markup and special characters that cannot be spoken, "
        "but do keep quotation marks, dashes, and other punctuation that affects how the text is spoken. "
        "Please fix any spelling errors that could lead to mispronounciations. "
    )
    model = "gemini-2.5-pro"
    config = genai.types.GenerateContentConfig(
        thinking_config=genai.types.ThinkingConfig(
            thinking_budget=-1,
        ),
        system_instruction=[
            genai.types.Part.from_text(text=prompt),
        ],
    )

    def generate(contents: genai.types.Content) -> str:
        while 1:
            try:
                response = client.models.generate_content(
                    model=model,
                    config=config,
                    contents=contents,
                )
                if not response.text:
                    raise ValueError("No text generated")
                return response.text
            except genai.errors.ServerError:
                sleep(1)

    with (
        zipfile.ZipFile(arguments.epub, "r") as epub_file,
        zipfile.ZipFile(arguments.epub.with_suffix(".zip"), "a") as zip_file,
    ):
        root = ElementTree.fromstring(epub_file.read("META-INF/container.xml").decode())

        for rootfile in root.findall("*/*"):
            full_path = rootfile.get("full-path")
            if not full_path:
                continue
            root = ElementTree.fromstring(epub_file.read(full_path))
            for item in root.findall("{http://www.idpf.org/2007/opf}manifest/*"):
                href = item.get("href")
                if not href or not href.endswith(".xhtml"):
                    continue
                arcname = path.basename(href).removesuffix(".xhtml")
                if arcname in zip_file.namelist():
                    continue

                xhtml = epub_file.read(
                    path.join(path.dirname(full_path), href)
                ).decode()

                root = ElementTree.fromstring(xhtml)
                item_text = ElementTree.tostring(
                    root, encoding="unicode", method="text"
                )

                if not item_text.strip():
                    continue

                contents = genai.types.Content(
                    role="user",
                    parts=[
                        genai.types.Part.from_text(text=xhtml),
                    ],
                )
                item_script = generate(contents=contents)

                for line in item_script.splitlines():
                    if not line.startswith("Speaker 1:"):
                        print(line)
                    line = line.removeprefix("Speaker 1:").strip()
                    item_text = item_text.replace(line, "", 1)

                item_text = item_text.strip()
                if item_text:
                    warn(
                        f"Warning: Some text was not included in the script: {item_text}"
                    )

                with zip_file.open(arcname, "w") as script_file:
                    script_file.write(item_script.encode())


def speak() -> None:
    try:
        _speak()
    except BdbQuit:
        pass
    except Exception:
        import traceback

        traceback.print_exc()
        import pdb

        pdb.post_mortem()


def _speak() -> None:
    argument_parser = ArgumentParser()

    argument_parser.add_argument("--script", type=Path, required=True)
    arguments = argument_parser.parse_args()

    chapters: dict[str, str] = dict()
    with zipfile.ZipFile(arguments.script, "r") as scipt_file:
        for name in scipt_file.namelist():
            chapters[name] = scipt_file.read(name).decode()

    import torch
    from vibevoice.modular.modeling_vibevoice_inference import (
        VibeVoiceForConditionalGenerationInference,
    )
    from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

    load_dtype = torch.bfloat16
    attn_impl_primary = "flash_attention_2"
    model_path = "aoi-ot/VibeVoice-Large"

    model = VibeVoiceForConditionalGenerationInference.from_pretrained(
        model_path,
        torch_dtype=load_dtype,
        device_map="cuda",
        attn_implementation=attn_impl_primary,
    )
    model.eval()
    model.set_ddpm_inference_steps(num_steps=10)

    # model.generation_config.cache_implementation = "static"

    torch._dynamo.config.capture_dynamic_output_shape_ops = True
    torch._dynamo.config.capture_scalar_outputs = True
    torch.set_float32_matmul_precision("high")
    model.forward = torch.compile(model.forward)

    processor = VibeVoiceProcessor.from_pretrained(model_path)

    base_path = Path.cwd() / arguments.script.stem
    base_path.mkdir(exist_ok=True, parents=True)

    audio_paths: dict[str, Path] = dict()
    audio_durations: dict[str, float] = dict()
    for chapter_name, script in chapters.items():
        chapter_name = re.sub(r"^\d+_", "", chapter_name)
        audio_path = base_path / f"{chapter_name}.wav"
        chapter_name = chapter_name.replace("_", " ")
        audio_paths[chapter_name] = audio_path
        if audio_path.exists():
            continue

        inputs = processor(
            text=[script],
            voice_samples=[["vibevoice/demo/voices/en-Alice_woman.wav"]],
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        for key, value in inputs.items():
            if torch.is_tensor(value):
                inputs[key] = value.to("cuda")

        cfg_scale = 1.3
        outputs = model.generate(
            **inputs,
            max_new_tokens=None,
            cfg_scale=cfg_scale,
            tokenizer=processor.tokenizer,
            generation_config=dict(do_sample=False),
            verbose=True,
            is_prefill=True,
        )

        processor.save_audio(
            outputs.speech_outputs[0],  # First (and only) batch item
            output_path=audio_path,
        )
        audio_durations[chapter_name] = (
            outputs.speech_outputs[0].numel() / processor.audio_processor.sampling_rate
        )

    metadata_path = base_path / "metadata.txt"
    with metadata_path.open("w") as file_handle:
        file_handle.write(f""";FFMETADATA1
title={arguments.script.stem}
stereo_mode=mono
""")
        start = 0.0
        for chapter_name, duration in audio_durations.items():
            file_handle.write(f"""[CHAPTER]
TIMEBASE=1/1000
START={start * 1_000:.0f}
END={(start + duration) * 1_000:.0f}
title={chapter_name}
""")
            start += duration

    inputs_path = base_path / "inputs.txt"
    with inputs_path.open("w") as file_handle:
        for audio_path in audio_paths.values():
            file_handle.write(f"file '{audio_path}'\n")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found")

    concatenated_path = base_path / "concatenated.m4a"
    check_call(
        [
            ffmpeg,
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            f"{inputs_path}",
            "-b:a",
            "96k",
            f"{concatenated_path}",
        ]
    )

    check_call(
        [
            ffmpeg,
            "-i",
            f"{concatenated_path}",
            "-i",
            f"{metadata_path}",
            "-map_metadata",
            "1",
            "-c",
            "copy",
            f"{arguments.script.stem}.m4b",
        ]
    )
