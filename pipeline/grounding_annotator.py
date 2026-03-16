"""
Annotate grounding bounding boxes with semantic names and interaction intents.

Each example directory (produced by grounding_generator.py) contains:
  - <id>.png              rendered screenshot
  - <id>_bbox.png         screenshot with bbox overlays
  - <id>_bboxes.json      bbox list (label, coords, html_snippet, ...)
  - page.html             source HTML
  - metadata.json         generation metadata

This module calls an LLM to add two fields to every interactive bbox:
  - "name"   : concise, specific human-readable name for the element
  - "intent" : list of 5 diverse natural-language instructions for interacting with it

Output is written to <example_dir>/annotated_bboxes.json.
"""

import os
import re
import json
from multiprocessing import Pool, cpu_count
from functools import partial

from tqdm import tqdm
from openai import OpenAI
import anthropic

from .llm_utils import call_openai_batch, call_claude_batch

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_CUSTOM_ID_PREFIX = "anno-"

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
ANNO_SYSTEM_PROMPT = """You are a UI annotation expert creating training data for GUI agents.

You will be given:
1. The HTML source code for a rendered UI screenshot
2. A JSON list of detected UI elements (bounding boxes) with their labels and HTML snippets

Your job is to annotate each **interactive** UI element with:
- "name"   : A concise, specific name that uniquely identifies the element and its function.
             Bad:  "Button", "Input", "Container"
             Good: "Submit order button", "Email address input", "Bold formatting toolbar button",
                   "File menu", "Search shapes input", "Add new page button"
- "intent" : A list of EXACTLY 5 diverse natural-language instructions that a user or
             GUI agent would issue to interact with this element. Vary the phrasing:
             mix imperative commands, goal-oriented descriptions, and task framings.
             Example for a Bold button:
               ["Click the Bold button to bold the selected text",
                "Toggle bold formatting on the highlighted content",
                "Make the selected text bold",
                "Apply bold style to the current selection",
                "Press the Bold toolbar button"]

## Which elements to annotate:
- Comprehensively annotate all elements a user would directly click, type into, drag, scroll, hover, refer to, or otherwise interact with.
- Include: buttons, inputs, checkboxes, selects, tabs, menu items, links, sliders, color swatches, text areas, important information,
           icon buttons, toolbar controls, nav items, list items with actions, and any other interactive elements.
- Include key information: even some elements are not interactive, annotate them if they contain critical information.
- Skip: purely decorative shapes, elements with no direct interaction, text/descriptions that are not very informational, dividers/separators.
- If there are multiple elements referencing the same underlying interactive component, annotate the most semantically meaningful one.

## Output format:
Return ONLY a valid JSON array -- no markdown, no explanation, no preamble:
[
  {
    "label": "<verbatim copy of the label field from the input>",
    "name": "<specific descriptive name>",
    "intent": ["<intent 1>", "<intent 2>", "<intent 3>", "<intent 4>", "<intent 5>"]
  },
  ...
]
The "label" value MUST exactly match the corresponding label in the input."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _build_user_content(html_code, bboxes):
    """Compose the user-turn annotation request from html + bboxes."""
    MAX_HTML = 40_000
    if len(html_code) > MAX_HTML:
        html_code = html_code[:MAX_HTML] + "\n<!-- [HTML truncated for length] -->"

    bboxes_json = json.dumps(bboxes, indent=2, ensure_ascii=False)

    return (
        "## HTML Source:\n"
        f"```html\n{html_code}\n```\n\n"
        "## UI Elements (bounding boxes) to annotate:\n"
        f"```json\n{bboxes_json}\n```\n\n"
        "Annotate each interactive element. "
        "Return ONLY the JSON array, nothing else."
    )


def _parse_annotations(text):
    """Extract a JSON annotation list from a raw LLM response string."""
    try:
        m = re.search(r"```json\s*([\s\S]*?)```", text)
        if m:
            return json.loads(m.group(1).strip())
        m = re.search(r"\[\s*\{[\s\S]*?\}\s*\]", text)
        if m:
            return json.loads(m.group(0))
    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}")
    return None


def _merge_annotations(bboxes, annotations):
    """Merge annotation dicts into the original bbox list by exact label match."""
    anno_map = {a["label"]: a for a in annotations if "label" in a}
    result = []
    for bbox in bboxes:
        b = dict(bbox)
        anno = anno_map.get(b.get("label", ""))
        if anno:
            b["name"] = anno.get("name", "")
            b["intent"] = anno.get("intent", [])
        result.append(b)
    return result


def _load_example(example_dir):
    """Load page.html and *_bboxes.json from an example directory."""
    example_id = os.path.basename(example_dir.rstrip("/"))
    html_path = os.path.join(example_dir, "page.html")
    bboxes_path = os.path.join(example_dir, f"{example_id}_bboxes.json")

    for path in (html_path, bboxes_path):
        if not os.path.exists(path):
            print(f"Missing file: {path}")
            return None

    with open(html_path, "r", encoding="utf-8") as f:
        html_code = f.read()
    with open(bboxes_path, "r", encoding="utf-8") as f:
        bboxes = json.load(f)
    return html_code, bboxes


# ---------------------------------------------------------------------------
# Annotator
# ---------------------------------------------------------------------------

class GroundingAnnotator:
    """Annotate grounding bboxes with semantic names and interaction intents."""

    def __init__(self, args):
        self.model_name = args.model_name

        if "gpt" in self.model_name:
            self.client = OpenAI(api_key=args.openai_api_key)
        elif "claude" in self.model_name:
            self.client = anthropic.Anthropic(api_key=args.anthropic_api_key)
        else:
            raise ValueError("model_name must contain 'gpt' or 'claude'")

        self.output_dir = getattr(args, "output_dir", "./output")
        self.data_folder = getattr(args, "data_folder", "data")
        self.anno_batch_output_dir = os.path.join(self.output_dir, "anno_batch_output")
        self.anno_batch_prompt_dir = os.path.join(self.output_dir, "anno_batch_prompt")

        os.makedirs(self.anno_batch_output_dir, exist_ok=True)
        os.makedirs(self.anno_batch_prompt_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Single (demo) annotation
    # ------------------------------------------------------------------

    def annotate_single(self, example_dir):
        """
        Annotate one example interactively.

        Reads page.html and *_bboxes.json, calls the LLM, merges annotations,
        and writes annotated_bboxes.json.

        Returns the annotated bbox list, or None on failure.
        """
        example_id = os.path.basename(example_dir.rstrip("/"))
        output_path = os.path.join(example_dir, "annotated_bboxes.json")

        loaded = _load_example(example_dir)
        if loaded is None:
            return None
        html_code, bboxes = loaded

        print(f"Annotating {example_id} ({len(bboxes)} bboxes)...")
        user_content = _build_user_content(html_code, bboxes)
        response = self._call_model(user_content)

        if not response:
            print("Error: no response from model")
            return None

        annotations = _parse_annotations(response)
        if not annotations:
            print(f"Error: could not parse annotations.\nRaw (first 500 chars):\n{response[:500]}")
            return None

        annotated = _merge_annotations(bboxes, annotations)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(annotated, f, indent=2, ensure_ascii=False)

        n = sum(1 for b in annotated if "name" in b)
        print(f"Annotated {example_id}: {n}/{len(bboxes)} elements -> {output_path}")
        return annotated

    # ------------------------------------------------------------------
    # Batch submission
    # ------------------------------------------------------------------

    def generate_batch_prompts(self, example_dirs, batch_size=1000, upload=True):
        """Build and optionally upload batch annotation requests."""
        id2prompt = {}
        skipped = 0

        with tqdm(example_dirs, unit="ex", desc="Building prompts", ncols=100) as pbar:
            for example_dir in pbar:
                example_id = os.path.basename(example_dir.rstrip("/"))
                pbar.set_postfix({"id": example_id[:40]})

                loaded = _load_example(example_dir)
                if loaded is None or not loaded[1]:
                    skipped += 1
                    continue

                html_code, bboxes = loaded
                full_prompt = ANNO_SYSTEM_PROMPT + "\n\n" + _build_user_content(html_code, bboxes)
                custom_id = f"{_CUSTOM_ID_PREFIX}{example_id}"
                id2prompt[custom_id] = full_prompt

        if skipped:
            print(f"Skipped {skipped} examples (missing files or empty bboxes).")
        if not id2prompt:
            print("Warning: no prompts generated.")
            return []

        print(f"Prepared {len(id2prompt)} annotation requests.")

        if "gpt" in self.model_name:
            return call_openai_batch(
                self.client, self.model_name, id2prompt,
                self.anno_batch_prompt_dir, batch_size, upload, category="anno",
            )
        else:
            return call_claude_batch(
                self.client, self.model_name, id2prompt,
                self.anno_batch_prompt_dir, batch_size, upload, category="anno",
            )

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def process_batch_responses(self, batch_response_file, num_processes=None,
                                skip_processed=True):
        """Process a downloaded batch annotation response JSONL."""
        if num_processes is None:
            num_processes = max(1, cpu_count() - 1)

        print(f"Processing batch annotations from: {batch_response_file}")

        batch_file_path = os.path.join(self.anno_batch_output_dir, batch_response_file)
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
                example_id = custom_id[len(_CUSTOM_ID_PREFIX):]
                response_data.append((example_id, content))
            except Exception as e:
                print(f"Error extracting {resp.get('custom_id', '?')}: {e}")

        # Pre-filter
        pre_skipped = 0
        if skip_processed:
            filtered = []
            for item in response_data:
                anno_path = os.path.join(
                    self.output_dir, self.data_folder, item[0], "annotated_bboxes.json",
                )
                if os.path.exists(anno_path):
                    pre_skipped += 1
                else:
                    filtered.append(item)
            if pre_skipped:
                print(f"Pre-skipped {pre_skipped} already-annotated ({len(filtered)} remaining)")
            response_data = filtered

        if not response_data:
            print(f"Annotation batch complete! Already annotated: {pre_skipped}")
            return

        process_func = partial(
            _process_single_anno_response,
            output_dir=self.output_dir,
            data_folder=self.data_folder,
        )

        ok = skipped = fail = 0
        try:
            with Pool(processes=num_processes) as pool:
                with tqdm(total=len(response_data), desc="Annotating", unit="ex", ncols=100) as pbar:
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
        print(f"\nAnnotation batch complete!")
        print(f"  New: {ok} | Skipped: {total_skip} | Failed: {fail} | Total: {total}")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _call_model(self, user_content):
        """Call the LLM with the annotation system prompt + user content."""
        try:
            if "gpt" in self.model_name:
                resp = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": ANNO_SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    max_tokens=16_000,
                )
                return resp.choices[0].message.content
            else:
                resp = self.client.messages.create(
                    model=self.model_name,
                    system=ANNO_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_content}],
                    max_tokens=16_000,
                )
                return resp.content[0].text
        except Exception as e:
            print(f"API error: {e}")
            return None


# ---------------------------------------------------------------------------
# Multiprocessing worker
# ---------------------------------------------------------------------------

def _process_single_anno_response(response_data, output_dir, data_folder):
    """Worker: parse one batch annotation response and write annotated_bboxes.json."""
    example_id = "unknown"
    try:
        example_id, response_content = response_data
        example_dir = os.path.join(output_dir, data_folder, example_id)
        output_path = os.path.join(example_dir, "annotated_bboxes.json")

        if os.path.exists(output_path):
            return "SKIPPED"

        bboxes_path = os.path.join(example_dir, f"{example_id}_bboxes.json")
        if not os.path.exists(bboxes_path):
            print(f"  {example_id}: bboxes file not found")
            return None

        with open(bboxes_path, "r", encoding="utf-8") as f:
            bboxes = json.load(f)

        annotations = _parse_annotations(response_content)
        if not annotations:
            print(f"  {example_id}: no annotations found in response")
            return None

        # Merge by label, keep only annotated elements with non-empty name+intent
        anno_map = {a["label"]: a for a in annotations if "label" in a}
        annotated = []
        for bbox in bboxes:
            b = dict(bbox)
            anno = anno_map.get(b.get("label", ""))
            if anno:
                b["name"] = anno.get("name", "")
                b["intent"] = anno.get("intent", [])
                if b["name"] and b["intent"]:
                    annotated.append(b)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(annotated, f, indent=2, ensure_ascii=False)

        n = sum(1 for b in annotated if "name" in b)
        print(f"  {example_id}: {n}/{len(bboxes)} elements annotated")
        return annotated

    except Exception as e:
        print(f"Error processing {example_id}: {e}")
        return None
