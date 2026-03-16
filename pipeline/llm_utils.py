"""
LLM API utilities for single-call and batch inference (OpenAI & Anthropic).
"""

import os
import re
import json
import copy
import base64
import random
from io import BytesIO
from datetime import datetime

from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Image encoding
# ---------------------------------------------------------------------------
_CLAUDE_IMAGE_MAX_BYTES = 5 * 1024 * 1024  # 5 MB hard limit enforced by Claude API


def encode_image_for_api(img):
    """
    Encode a PIL Image as (base64_str, media_type) for the Claude API.

    Resizes the image progressively if the encoded PNG would exceed the 5 MB
    Claude API limit, falling back to JPEG compression when necessary.
    """
    target = int(_CLAUDE_IMAGE_MAX_BYTES * 0.90)  # 4.5 MB safety margin

    buffered = BytesIO()
    img.save(buffered, format="PNG")
    data = buffered.getvalue()

    if len(data) <= target:
        return base64.b64encode(data).decode("utf-8"), "image/png"

    scale = (target / len(data)) ** 0.5
    new_w = max(1, int(img.width * scale))
    new_h = max(1, int(img.height * scale))
    print(f"  Image too large ({len(data) / 1024 / 1024:.1f} MB), resizing to {new_w}x{new_h}")
    resized = img.resize((new_w, new_h), Image.LANCZOS)

    buffered = BytesIO()
    resized.save(buffered, format="PNG")
    data = buffered.getvalue()

    if len(data) <= target:
        return base64.b64encode(data).decode("utf-8"), "image/png"

    for quality in [90, 75, 60]:
        buffered = BytesIO()
        resized.convert("RGB").save(buffered, format="JPEG", quality=quality)
        data = buffered.getvalue()
        if len(data) <= target:
            print(f"  Using JPEG (quality={quality}): {len(data) / 1024 / 1024:.1f} MB")
            return base64.b64encode(data).decode("utf-8"), "image/jpeg"

    print(f"  Warning: image still {len(data) / 1024 / 1024:.1f} MB after compression")
    return base64.b64encode(data).decode("utf-8"), "image/jpeg"


# ---------------------------------------------------------------------------
# Single-call helpers
# ---------------------------------------------------------------------------

def call_openai(client, model_name, prompt, images=None):
    """Call OpenAI chat completion API with an optional list of PIL images."""
    try:
        content = [{"type": "text", "text": prompt}]

        if images:
            for img in images:
                buffered = BytesIO()
                img.save(buffered, format="PNG")
                img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{img_str}"},
                })

        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a talented front-end programmer."},
                {"role": "user", "content": content},
            ],
        )
        return response.choices[0].message.content

    except Exception as e:
        print(f"Error calling OpenAI API: {e}")
        return None


def call_claude(client, model_name, prompt, images=None, max_tokens=20000):
    """Call Anthropic Messages API with an optional list of PIL images."""
    try:
        content = [{"type": "text", "text": prompt}]

        if images:
            for img in images:
                img_str, media_type = encode_image_for_api(img)
                content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": img_str,
                    },
                })

        message = client.messages.create(
            model=model_name,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_tokens,
        )
        return message.content[0].text

    except Exception as e:
        print(f"Error calling Claude API: {e}")
        return None


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------

def _save_batch_file(batch_inputs, batch_id, model_name, pipeline_name, save_dir):
    """Write a list of batch entries to a timestamped JSONL file."""
    model_short = model_name.replace("gpt-", "gpt").replace("claude-", "claude").replace("-", "")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{pipeline_name}_{model_short}_{batch_id}_{timestamp}.jsonl"
    output_path = os.path.join(save_dir, filename)

    with open(output_path, "w", encoding="utf-8") as f:
        for entry in batch_inputs:
            f.write(json.dumps(entry) + "\n")

    print(f"Saved batch file: {output_path}")
    return output_path


def call_openai_batch(client, model_name, id2prompt, save_dir, batch_size=5000,
                      upload=True, category=None):
    """Create and optionally upload batch requests for the OpenAI Batch API."""
    openai_batch_template = {
        "custom_id": "request-1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": model_name,
            "messages": [],
        },
    }

    def _make_entry(custom_id, prompt):
        entry = copy.deepcopy(openai_batch_template)
        entry["custom_id"] = custom_id
        entry["body"]["messages"] = [
            {"role": "system", "content": "You are a talented front-end programmer."},
            {"role": "user", "content": prompt},
        ]
        return entry

    batches = [
        dict(list(id2prompt.items())[i : i + batch_size])
        for i in range(0, len(id2prompt), batch_size)
    ]
    batch_file_names = []

    for batch_id, batch in enumerate(batches):
        batch_inputs = []
        with tqdm(batch.items(), total=len(batch), unit="req",
                  desc=f"Building entries (chunk {batch_id + 1}/{len(batches)})", ncols=100) as pbar:
            for custom_id, prompt in pbar:
                batch_inputs.append(_make_entry(custom_id, prompt))

        pipeline_name = custom_id.split("-")[0]
        if category:
            pipeline_name = f"{category}_{pipeline_name}"

        file_name = _save_batch_file(batch_inputs, batch_id, model_name, pipeline_name, save_dir)
        batch_file_names.append(file_name)

        if upload:
            print(f"Uploading chunk {batch_id + 1}/{len(batches)} ({len(batch_inputs)} requests) to OpenAI...")
            batch_input_file = client.files.create(file=open(file_name, "rb"), purpose="batch")
            client.batches.create(
                input_file_id=batch_input_file.id,
                endpoint="/v1/chat/completions",
                completion_window="24h",
                metadata={
                    "description": (
                        f"Batch for {pipeline_name} using {model_name} "
                        f"created at {datetime.now().isoformat()}"
                    )
                },
            )
            print(f"  Chunk {batch_id + 1} uploaded (file_id={batch_input_file.id})")

    return batch_file_names


def call_claude_batch(client, model_name, id2prompt, save_dir, batch_size=5000,
                      upload=True, category=None):
    """Create and optionally upload batch requests for the Anthropic Batch API."""
    anthropic_batch_template = {
        "custom_id": "request-1",
        "params": {
            "model": model_name,
            "max_tokens": 64000,
            "messages": [{"role": "user", "content": ""}],
        },
    }

    def _make_entry(custom_id, prompt):
        entry = copy.deepcopy(anthropic_batch_template)
        entry["custom_id"] = custom_id
        entry["params"]["messages"] = [{"role": "user", "content": prompt}]
        return entry

    batches = [
        dict(list(id2prompt.items())[i : i + batch_size])
        for i in range(0, len(id2prompt), batch_size)
    ]
    batch_file_names = []

    for batch_id, batch in enumerate(batches):
        batch_inputs = []
        with tqdm(batch.items(), total=len(batch), unit="req",
                  desc=f"Building entries (chunk {batch_id + 1}/{len(batches)})", ncols=100) as pbar:
            for custom_id, prompt in pbar:
                batch_inputs.append(_make_entry(custom_id, prompt))

        pipeline_name = custom_id.split("-")[0]
        if category:
            pipeline_name = f"{category}_{pipeline_name}"

        file_name = _save_batch_file(batch_inputs, batch_id, model_name, pipeline_name, save_dir)
        batch_file_names.append(file_name)

        if upload:
            from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
            from anthropic.types.messages.batch_create_params import Request

            requests = []
            with tqdm(batch.items(), total=len(batch), unit="req",
                      desc=f"Preparing upload (chunk {batch_id + 1}/{len(batches)})", ncols=100) as pbar:
                for custom_id, prompt in pbar:
                    requests.append(
                        Request(
                            custom_id=custom_id,
                            params=MessageCreateParamsNonStreaming(
                                model=model_name,
                                max_tokens=64000,
                                messages=[{"role": "user", "content": prompt}],
                            ),
                        )
                    )
            print(f"Uploading chunk {batch_id + 1}/{len(batches)} ({len(requests)} requests) to Anthropic...")
            message_batch = client.messages.batches.create(requests=requests)
            print(f"  Chunk {batch_id + 1} uploaded (batch_id={message_batch.id})")

    return batch_file_names


# ---------------------------------------------------------------------------
# Persona
# ---------------------------------------------------------------------------

def get_random_persona(seed=42, cache_path=None):
    """
    Return a random persona string from data/persona.jsonl.

    Args:
        seed:       Random seed for reproducibility.
        cache_path: Optional JSON file tracking used personas (prevents repeats).
    """
    persona_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "persona.jsonl",
    )
    with open(persona_file, "r") as f:
        all_personas = [json.loads(line)["persona"] for line in f]

    if cache_path:
        used = set()
        if os.path.exists(cache_path):
            with open(cache_path, "r") as f:
                used = set(json.load(f))

        available = [p for p in all_personas if p not in used]
        if not available:
            print("Warning: All personas have been used. Resetting persona cache.")
            available = all_personas
            used = set()

        random.seed(seed)
        chosen = random.choice(available)

        used.add(chosen)
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(list(used), f, indent=2)
    else:
        random.seed(seed)
        chosen = random.choice(all_personas)

    return chosen
