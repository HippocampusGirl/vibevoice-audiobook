import zipfile
from argparse import ArgumentParser
from os import path
from pathlib import Path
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
    )
    model = "gemini-flash-latest"
    config = genai.types.GenerateContentConfig(
        thinking_config=genai.types.ThinkingConfig(
            thinking_budget=0,
        ),
        system_instruction=[
            genai.types.Part.from_text(text=prompt),
        ],
    )

    script = ""

    with zipfile.ZipFile(arguments.epub, "r") as zip_file:
        root = ElementTree.fromstring(zip_file.read("META-INF/container.xml").decode())

        for rootfile in root.findall("*/*"):
            full_path = rootfile.get("full-path")
            if not full_path:
                continue
            root = ElementTree.fromstring(zip_file.read(full_path))
            for item in root.findall("{http://www.idpf.org/2007/opf}manifest/*"):
                href = item.get("href")
                if not href or not href.endswith(".xhtml"):
                    continue
                href = path.join(path.dirname(full_path), href)
                xhtml = zip_file.read(href).decode()

                root = ElementTree.fromstring(xhtml)
                item_text = ElementTree.tostring(
                    root, encoding="unicode", method="text"
                )

                contents = genai.types.Content(
                    role="user",
                    parts=[
                        genai.types.Part.from_text(text=xhtml),
                    ],
                )

                response = client.models.generate_content(
                    model=model,
                    config=config,
                    contents=contents,
                )
                item_script = response.text
                if not item_script:
                    raise ValueError("No script generated")

                for line in item_script.splitlines():
                    if not line.startswith("Speaker 1:"):
                        print(line)
                    line = line.removeprefix("Speaker 1:").strip()
                    item_text = item_text.replace(line, "", count=1)

                item_text = item_text.strip()
                if item_text:
                    warn(
                        f"Warning: Some text was not included in the script: {item_text}"
                    )

                script += item_script
                if not script.endswith("\n"):
                    script += "\n"

    output_path = arguments.epub.with_suffix(".script.txt")
    with open(output_path, "w") as output_file:
        output_file.write(script)


def speak() -> None:
    argument_parser = ArgumentParser()

    argument_parser.add_argument("--script", type=Path, required=True)
    arguments = argument_parser.parse_args()

    with arguments.script.open("r") as script_file:
        script = script_file.read()

    from vibevoice.modular.modeling_vibevoice_inference import (
        VibeVoiceForConditionalGenerationInference,
    )
    from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
    import torch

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

    processor = VibeVoiceProcessor.from_pretrained(model_path)
    inputs = processor(
        text=[script],
        voice_samples=[["vibevoice/demo/voices/en-Alice_woman.wav"]],
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )

    print(inputs)
