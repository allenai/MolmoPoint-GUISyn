"""
Synthetic grounding data generation.

Given a context description (e.g. "MacOS system, using VSCode") or a reference
screenshot image, an LLM generates self-contained HTML that is rendered into
a screenshot with automatically extracted bounding boxes.
"""

import io
import os
import re
import json
import uuid
import random
import shutil
from multiprocessing import Pool, cpu_count
from functools import partial

from PIL import Image
from tqdm import tqdm
from openai import OpenAI
import anthropic

from .llm_utils import (
    call_openai,
    call_claude,
    call_openai_batch,
    call_claude_batch,
    encode_image_for_api,
    get_random_persona,
)
from .bbox_extractor import HTMLBoundingBoxExtractor

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

GROUNDING_SYSTEM_PROMPT = """You are an expert UX designer and front-end developer specializing in creating realistic HTML simulations of digital environments.

Your task is to generate realistic screenshot simulations based on the user's context description.

## Screen State Requirements:
- **Mid-task preferred**: Each screenshot must capture a user actively in the middle of a real-world digital task. Show evidence of ongoing work: open files with content, partially filled forms, conversations in progress, commands with output, etc.
- **Rich, specific content**: Populate all UI regions with realistic, plausible data -- real-looking filenames, meaningful text, specific dates/names/values. No Lorem ipsum, no generic "Sample Title" placeholders.
- **Dynamic UI signals**: Include active states that occur during tasks -- open dropdowns or context menus, selected text, modal dialogs, autocomplete suggestions, visible notifications or progress indicators.

## Design Requirements:
- **Realism**: Accurately simulate realistic digital environments
- **Aesthetics**: Create visually appealing, well-structured interfaces with appropriate layout, colors, and typography
- **Completeness**: Include all necessary UI elements that would exist in such an environment
- **Sophistication**: Use professional UI elements such as SVGs, vector graphics, and modern design patterns
  - Do NOT use emojis as UI elements
  - Avoid overly simplistic or placeholder designs

## Element Identification:
- Assign a **unique** semantic class and id to every interactive and important element
- This is critical for grounding future actions and extracting bounding boxes
- Use descriptive, semantic naming (e.g., "search-button", "main-menu", "login-form")

## Images:
- If images are needed, use ONLY publicly accessible image URLs
- Consider using placeholder image services (e.g., placeholder.com, unsplash.com, picsum.photos)
- Provide alt text for all images

## Technical Requirements:
- Generate a single, self-contained HTML file
- Include all CSS styling inline within `<style>` tags
- Include any JavaScript inline within `<script>` tags (if needed)
- Ensure the design fits within the specified dimensions"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _infer_dimensions_from_html(html_code):
    """Try to infer viewport dimensions from the HTML (meta viewport or body CSS)."""
    if not html_code:
        return None

    meta_match = re.search(
        r'<meta[^>]+name=["\']viewport["\'][^>]+content=[^"\']*width=(\d+)',
        html_code, re.IGNORECASE,
    )
    if meta_match:
        width = int(meta_match.group(1))
        body_block = re.search(r'body\s*\{([^}]+)\}', html_code, re.IGNORECASE | re.DOTALL)
        if body_block:
            h_match = re.search(r'height\s*:\s*(\d+)px', body_block.group(1), re.IGNORECASE)
            if h_match:
                return [width, int(h_match.group(1))]

    body_block = re.search(r'body\s*\{([^}]+)\}', html_code, re.IGNORECASE | re.DOTALL)
    if body_block:
        block = body_block.group(1)
        w_match = re.search(r'width\s*:\s*(\d+)px', block, re.IGNORECASE)
        h_match = re.search(r'height\s*:\s*(\d+)px', block, re.IGNORECASE)
        if w_match and h_match:
            return [int(w_match.group(1)), int(h_match.group(1))]

    return None


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class GroundingGenerator:
    """Generate synthetic grounding data from context descriptions or reference images."""

    def __init__(self, args):
        self.model_name = args.model_name

        if "gpt" in self.model_name:
            self.client = OpenAI(api_key=args.openai_api_key)
        elif "claude" in self.model_name:
            self.client = anthropic.Anthropic(api_key=args.anthropic_api_key)
        else:
            raise ValueError("Model must contain 'gpt' or 'claude'")

        self.output_dir = getattr(args, "output_dir", "./output")
        self.batch_output_dir = os.path.join(self.output_dir, "batch_output")
        self.batch_prompt_dir = os.path.join(self.output_dir, "batch_prompt")

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.batch_output_dir, exist_ok=True)
        os.makedirs(self.batch_prompt_dir, exist_ok=True)

        self.seed = getattr(args, "seed", 42)
        random.seed(self.seed)

        self.only_leaf_boxes = getattr(args, "only_leaf_boxes", False)
        self.persona_cache_path = getattr(args, "persona_cache", None)

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def create_prompt(self, context, dimensions=None, persona=None):
        """Build the generation prompt from a text context."""
        dimensions_text = ""
        if dimensions:
            dimensions_text = f"\n- Target dimensions: {dimensions[0]}x{dimensions[1]} pixels"

        persona_section = ""
        if persona:
            persona_section = (
                f"\n\n## User Persona:\n{persona}\n"
                "- When persona is provided, tailor the screenshot to reflect their "
                "preferences, tools, and style."
            )

        return f"""{GROUNDING_SYSTEM_PROMPT}

## User Context:
{context}{dimensions_text}{persona_section}

## Output Format:
You must provide your response in the following structured format:

<description>
[Provide a detailed description of the screenshot, including the layout, colors, fonts, and any specific elements that should be present.]
</description>

<platform>
[Specify the operating system or environment, such as "Windows 10", "MacOS Big Sur", "Ubuntu 20.04", "iOS 16", "Android 13", etc.]
</platform>

<dimensions>
[width, height]
[Specify the width and height of the screenshot in pixels.]
</dimensions>

```html
[The complete, standalone HTML code that can be rendered into an image.]
```

Important:
- Ensure all CSS is inline within <style> tags
- Use semantic, unique class/id names for all interactive elements
- Make the design realistic and visually appealing
- Use public image URLs if images are needed
- Follow the output format strictly
- The screenshot MUST depict a mid-task state, not an initial or idle screen"""

    def create_image_reference_prompt(self, dimensions):
        """Build the prompt for reproducing a reference screenshot as HTML."""
        return f"""## Task:
A reference screenshot image is attached. Your task is to reproduce its **exact appearance** as a self-contained HTML file at {dimensions[0]}x{dimensions[1]} pixels.

Analyze every detail of the reference image and replicate:
- The overall layout and structure
- Colors, fonts, and typography
- All UI elements: icons, buttons, menus, toolbars, panels, and their content
- Spacing, sizing, and proportions of every element
- Any dynamic UI states visible (open menus, selected items, dialogs, highlighted text, etc.)
- Background textures, gradients, and shadows

## Design Requirements:
- **Pixel-accurate replication**: Match the reference screenshot as closely as possible
- **Sophistication**: Use SVGs and vector graphics to replicate icons and graphical elements
  - Do NOT use emojis as UI elements
- **Images**: If the reference contains images, use publicly accessible placeholder URLs

## Element Identification:
- Assign a **unique** semantic class/id to every interactive and important element
- Use descriptive, semantic naming (e.g., "search-button", "main-menu", "login-form")

## Technical Requirements:
- Generate a single, self-contained HTML file
- Include all CSS styling inline within `<style>` tags
- Include any JavaScript inline within `<script>` tags (if needed)

## Output Format:
<description>
[Describe what you see in the reference screenshot.]
</description>

<platform>
[Specify the operating system or environment depicted in the screenshot.]
</platform>

<dimensions>
[{dimensions[0]}, {dimensions[1]}]
</dimensions>

```html
[The complete, standalone HTML code that reproduces the reference screenshot.]
```

Important:
- Ensure all CSS is inline within <style> tags
- Use semantic, unique class/id names for all interactive elements
- Reproduce the reference screenshot as faithfully as possible"""

    # ------------------------------------------------------------------
    # Single demo generation
    # ------------------------------------------------------------------

    def generate_single(self, context=None, dimensions=None, reference_image=None):
        """
        Generate one example: LLM -> HTML -> rendered screenshot + bounding boxes.

        Args:
            context:          Text context (required unless reference_image is given).
            dimensions:       [width, height] in pixels (optional for text mode).
            reference_image:  Path or PIL Image. When given, reproduces the image as HTML.

        Returns:
            Parsed response dict, or None on failure.
        """
        images = None
        if reference_image is not None:
            if isinstance(reference_image, str):
                image_label = os.path.splitext(os.path.basename(reference_image))[0]
                reference_image = Image.open(reference_image)
            else:
                image_label = "reference_image"
            images = [reference_image]
            dimensions = [reference_image.width, reference_image.height]

        if images:
            print(f"Generating HTML reproduction from reference image ({dimensions[0]}x{dimensions[1]})")
            prompt = self.create_image_reference_prompt(dimensions)
            context = image_label
            persona = None
        else:
            if not context:
                raise ValueError("context is required when no reference_image is provided")
            persona = get_random_persona(self.seed, self.persona_cache_path)
            print(f"Generating screenshot for context: {context}")
            print(f"Persona: {persona}")
            prompt = self.create_prompt(context, dimensions, persona=persona)

        # Call model
        if "gpt" in self.model_name:
            response = call_openai(self.client, self.model_name, prompt, images=images)
        else:
            response = call_claude(self.client, self.model_name, prompt, images=images)

        if not response:
            print("Error: No response from model")
            return None

        parsed = self._parse_response(response, context)
        if parsed and persona:
            parsed["persona"] = persona

        if not parsed:
            print("Error: Failed to parse response")
            return None

        example_id = parsed["id"]
        example_dir = os.path.join(self.output_dir, "data", example_id)
        os.makedirs(example_dir, exist_ok=True)

        html_code = parsed.get("html_code", "")
        dims = parsed.get("dimensions", [1920, 1080])

        if html_code:
            success = self._render_and_save(html_code, example_id, example_dir, dims)
            if success:
                self._save_metadata(parsed, example_dir)
                print(f"Successfully generated: {example_id}")
                return parsed
            else:
                print(f"Failed to render: {example_id}")
                shutil.rmtree(example_dir, ignore_errors=True)
                return None
        else:
            print("Error: No HTML code found in response")
            shutil.rmtree(example_dir, ignore_errors=True)
            return None

    # ------------------------------------------------------------------
    # Batch generation
    # ------------------------------------------------------------------

    def generate_batch_prompts(self, contexts, batch_size=5000, upload=True,
                               image_mode=False):
        """
        Build (and optionally upload) batch prompts for the OpenAI/Anthropic batch API.

        Args:
            contexts:    List of context strings (text mode) or image paths (image mode).
            batch_size:  Max prompts per JSONL chunk.
            upload:      Upload to the batch API immediately.
            image_mode:  Treat contexts as image paths.

        Returns:
            List of generated JSONL file paths.
        """
        print(f"Generating {len(contexts)} prompts for {self.model_name}")

        id2prompt = {}
        model_short = self.model_name.replace("gpt-", "gpt").replace("claude-", "claude").replace("-", "")[:10]

        skipped = 0
        desc = "Encoding images" if image_mode else "Building prompts"
        with tqdm(enumerate(contexts), total=len(contexts), unit="item",
                  desc=desc, ncols=100) as pbar:
            for i, context_item in pbar:
                unique_id = str(uuid.uuid4())[:8]

                if image_mode:
                    image_path = context_item
                    pbar.set_postfix({"file": os.path.basename(image_path)[:30], "skip": skipped})
                    try:
                        image = Image.open(image_path)
                    except Exception as e:
                        print(f"\nWarning: Could not open image {image_path}: {e}")
                        skipped += 1
                        continue

                    dimensions = [image.width, image.height]
                    prompt_text = self.create_image_reference_prompt(dimensions)
                    image_label = os.path.splitext(os.path.basename(image_path))[0]

                    img_b64, media_type = encode_image_for_api(image)

                    if "claude" in self.model_name:
                        content = [
                            {"type": "text", "text": prompt_text},
                            {"type": "image", "source": {
                                "type": "base64", "media_type": media_type, "data": img_b64,
                            }},
                        ]
                    else:
                        content = [
                            {"type": "text", "text": prompt_text},
                            {"type": "image_url", "image_url": {
                                "url": f"data:{media_type};base64,{img_b64}",
                            }},
                        ]

                    context_short = re.sub(r"[^a-zA-Z0-9]", "_", image_label[:20].lower())
                    custom_id = f"grounding-{model_short}-{context_short}-{unique_id}"
                    id2prompt[custom_id] = content
                else:
                    if isinstance(context_item, dict):
                        context = context_item.get("context", "")
                        dimensions = context_item.get("dimensions", None)
                    else:
                        context = context_item
                        dimensions = None

                    pbar.set_postfix({"context": context[:30]})

                    persona = get_random_persona(self.seed + i, self.persona_cache_path)
                    prompt = self.create_prompt(context, dimensions, persona=persona)

                    context_short = re.sub(r"[^a-zA-Z0-9]", "_", context[:20].lower())
                    custom_id = f"grounding-{model_short}-{context_short}-{unique_id}"
                    id2prompt[custom_id] = prompt

        if skipped:
            print(f"Skipped {skipped} item(s) due to load errors.")
        if not id2prompt:
            print("Warning: No prompts generated.")
            return []

        if "gpt" in self.model_name:
            return call_openai_batch(
                self.client, self.model_name, id2prompt,
                self.batch_prompt_dir, batch_size, upload,
            )
        else:
            return call_claude_batch(
                self.client, self.model_name, id2prompt,
                self.batch_prompt_dir, batch_size, upload,
            )

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def process_batch_responses(self, batch_response_file, num_processes=None,
                                skip_processed=True):
        """Process downloaded batch response JSONL: parse, render, extract bboxes."""
        if num_processes is None:
            num_processes = max(1, cpu_count() - 1)

        print(f"Processing batch responses from: {batch_response_file}")
        print(f"Using {num_processes} processes | skip_processed={skip_processed}")

        batch_file_path = os.path.join(self.batch_output_dir, batch_response_file)
        with open(batch_file_path, "r", encoding="utf-8") as f:
            responses = [json.loads(line) for line in f if line.strip()]

        print(f"Loaded {len(responses)} responses")

        response_data = []
        for resp in responses:
            try:
                custom_id = resp["custom_id"]
                if "gpt" in self.model_name:
                    content = resp["response"]["body"]["choices"][0]["message"]["content"]
                else:
                    content = resp["result"]["message"]["content"][0]["text"]
                context = custom_id.split("-")[2] if len(custom_id.split("-")) > 2 else "unknown"
                response_data.append((custom_id, content, context))
            except Exception as e:
                print(f"Error extracting response {resp.get('custom_id', 'unknown')}: {e}")

        # Pre-filter already-processed
        pre_skipped = 0
        if skip_processed:
            filtered = []
            for item in response_data:
                meta_path = os.path.join(self.output_dir, "data", item[0], "metadata.json")
                if os.path.exists(meta_path):
                    pre_skipped += 1
                else:
                    filtered.append(item)
            if pre_skipped:
                print(f"Pre-skipped {pre_skipped} already-processed ({len(filtered)} remaining)")
            response_data = filtered

        if not response_data:
            print(f"Batch processing completed! Skipped: {pre_skipped}, nothing new.")
            return

        process_func = partial(
            _process_single_response,
            output_dir=self.output_dir,
            model_name=self.model_name,
            only_leaf_boxes=self.only_leaf_boxes,
        )

        ok = skipped = fail = 0
        try:
            with Pool(processes=num_processes) as pool:
                print(f"Processing {len(response_data)} responses...")
                with tqdm(total=len(response_data), desc="Processing", unit="resp", ncols=100) as pbar:
                    for result in pool.imap_unordered(process_func, response_data):
                        if result == "SKIPPED":
                            skipped += 1
                        elif result is not None:
                            ok += 1
                        else:
                            fail += 1
                        pbar.set_postfix({"ok": ok, "skip": skipped, "fail": fail})
                        pbar.update(1)
        except Exception as e:
            print(f"Error during multiprocessing: {e}")
            return

        total_skip = pre_skipped + skipped
        total = ok + total_skip + fail
        print(f"\nBatch processing completed!")
        print(f"  New: {ok} | Skipped: {total_skip} | Failed: {fail} | Total: {total}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_response(self, response, context):
        """Parse structured fields from the LLM response text."""
        description = ""
        m = re.search(r"<description>(.*?)</description>", response, re.DOTALL | re.IGNORECASE)
        if m:
            description = m.group(1).strip()

        platform = ""
        m = re.search(r"<platform>(.*?)</platform>", response, re.DOTALL | re.IGNORECASE)
        if m:
            platform = m.group(1).strip()

        dimensions = None
        m = re.search(
            r"<dimensions>\s*\[?\s*(\d+)[,\s]+(\d+)\s*\]?\s*</dimensions>",
            response, re.DOTALL | re.IGNORECASE,
        )
        if m:
            try:
                dimensions = [int(m.group(1)), int(m.group(2))]
            except Exception:
                pass

        html_code = ""
        m = re.search(r"```html(.*?)```", response, re.DOTALL)
        if m:
            html_code = m.group(1).strip()

        if dimensions is None and html_code:
            dimensions = _infer_dimensions_from_html(html_code)
        if dimensions is None:
            dimensions = [1920, 1080]

        if not html_code or not description:
            print("Warning: Missing required fields in response")
            return None

        unique_id = str(uuid.uuid4())[:8]
        context_short = re.sub(r"[^a-zA-Z0-9]", "_", context[:30].lower())

        return {
            "id": f"grounding-{context_short}-{unique_id}",
            "context": context,
            "description": description,
            "platform": platform,
            "dimensions": dimensions,
            "html_code": html_code,
            "model_name": self.model_name,
        }

    def _render_and_save(self, html_code, output_name, example_dir, dimensions):
        """Render HTML to image and extract bounding boxes."""
        try:
            plain_path = os.path.join(example_dir, f"{output_name}.png")
            bbox_img_path = os.path.join(example_dir, f"{output_name}_bbox.png")

            with HTMLBoundingBoxExtractor(
                viewport_width=dimensions[0], viewport_height=dimensions[1],
            ) as extractor:
                bboxes = extractor.extract(
                    html_code,
                    image_width=dimensions[0],
                    image_height=dimensions[1],
                    absolute_coords=True,
                    only_leaf_boxes=self.only_leaf_boxes,
                )

                plain_image = Image.open(io.BytesIO(extractor.page.screenshot()))
                plain_image.save(plain_path)

                extractor.visualize(
                    html_code, bounding_boxes=bboxes,
                    output_path=bbox_img_path, only_leaf_boxes=self.only_leaf_boxes,
                )

                bbox_path = os.path.join(example_dir, f"{output_name}_bboxes.json")
                with open(bbox_path, "w", encoding="utf-8") as f:
                    json.dump(bboxes, f, indent=2, ensure_ascii=False)

                print(f"Extracted {len(bboxes)} bounding boxes"
                      + (" (leaf only)" if self.only_leaf_boxes else ""))
                return True

        except Exception as e:
            print(f"Error rendering {output_name}: {e}")
            return False

    @staticmethod
    def _save_metadata(parsed, example_dir):
        """Write metadata.json and page.html to the example directory."""
        try:
            metadata = {k: v for k, v in parsed.items() if k != "html_code"}
            with open(os.path.join(example_dir, "metadata.json"), "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            with open(os.path.join(example_dir, "page.html"), "w", encoding="utf-8") as f:
                f.write(parsed.get("html_code", ""))
        except Exception as e:
            print(f"Error saving metadata: {e}")


# ---------------------------------------------------------------------------
# Multiprocessing worker (module-level for pickling)
# ---------------------------------------------------------------------------

def _process_single_response(response_data, output_dir, model_name, only_leaf_boxes=False):
    """Worker: parse one batch response, render, and save."""
    custom_id = "unknown"
    try:
        custom_id, response_content, context = response_data

        example_dir = os.path.join(output_dir, "data", custom_id)
        os.makedirs(example_dir, exist_ok=True)

        metadata_path = os.path.join(example_dir, "metadata.json")
        if os.path.exists(metadata_path):
            return "SKIPPED"

        # Parse response (inline to avoid pickling issues)
        description = ""
        m = re.search(r"<description>(.*?)</description>", response_content, re.DOTALL | re.IGNORECASE)
        if m:
            description = m.group(1).strip()

        platform = ""
        m = re.search(r"<platform>(.*?)</platform>", response_content, re.DOTALL | re.IGNORECASE)
        if m:
            platform = m.group(1).strip()

        dimensions = None
        m = re.search(
            r"<dimensions>\s*\[?\s*(\d+)[,\s]+(\d+)\s*\]?\s*</dimensions>",
            response_content, re.DOTALL | re.IGNORECASE,
        )
        if m:
            try:
                dimensions = [int(m.group(1)), int(m.group(2))]
            except Exception:
                pass

        html_code = ""
        m = re.search(r"```html(.*?)```", response_content, re.DOTALL)
        if m:
            html_code = m.group(1).strip()

        if dimensions is None and html_code:
            dimensions = _infer_dimensions_from_html(html_code)
        if dimensions is None:
            dimensions = [1920, 1080]

        if not html_code or not description:
            shutil.rmtree(example_dir, ignore_errors=True)
            return None

        # Render
        plain_path = os.path.join(example_dir, f"{custom_id}.png")
        bbox_img_path = os.path.join(example_dir, f"{custom_id}_bbox.png")

        with HTMLBoundingBoxExtractor(
            viewport_width=dimensions[0], viewport_height=dimensions[1],
        ) as extractor:
            bboxes = extractor.extract(
                html_code,
                image_width=dimensions[0],
                image_height=dimensions[1],
                absolute_coords=True,
                only_leaf_boxes=only_leaf_boxes,
            )

            plain_image = Image.open(io.BytesIO(extractor.page.screenshot()))
            plain_image.save(plain_path)

            extractor.visualize(
                html_code, bounding_boxes=bboxes,
                output_path=bbox_img_path, only_leaf_boxes=only_leaf_boxes,
            )

            bbox_path = os.path.join(example_dir, f"{custom_id}_bboxes.json")
            with open(bbox_path, "w", encoding="utf-8") as f:
                json.dump(bboxes, f, indent=2, ensure_ascii=False)

        # Save metadata + HTML
        metadata = {
            "id": custom_id, "context": context, "description": description,
            "platform": platform, "dimensions": dimensions, "model_name": model_name,
        }
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        with open(os.path.join(example_dir, "page.html"), "w", encoding="utf-8") as f:
            f.write(html_code)

        return metadata

    except Exception as e:
        print(f"Error processing {custom_id}: {e}")
        return None
