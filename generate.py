"""
CLI entry point for synthetic grounding data generation.

Usage:
  # Generate a single example from text context
  python generate.py --context "MacOS system, using VSCode with a Python project open"

  # Generate from a reference screenshot image
  python generate.py --reference_image screenshot.png

  # Build batch prompts from a text file (one context per line)
  python generate.py --mode batch_text --batch_input_file contexts.txt --upload_batch

  # Build batch prompts from images (one image path per line)
  python generate.py --mode batch_image --batch_input_file images.txt --upload_batch

  # Process downloaded batch results
  python generate.py --mode batch_process --batch_response_file results.jsonl
"""

import os
import sys
import argparse

from pipeline import GroundingGenerator


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic grounding data (screenshots + bounding boxes)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--model_name", type=str, default="claude-sonnet-4-6",
                        help="LLM model name (must contain 'gpt' or 'claude')")
    parser.add_argument("--openai_api_key", type=str, default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--anthropic_api_key", type=str, default=os.getenv("ANTHROPIC_API_KEY"))
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="Root output directory")
    parser.add_argument("--context", type=str, default=None,
                        help="Context description for single generation")
    parser.add_argument("--mode", type=str,
                        choices=["demo", "batch_text", "batch_image", "batch_process"],
                        default="demo",
                        help="Generation mode")
    parser.add_argument("--batch_input_file", type=str, default=None,
                        help="Input file for batch modes (one item per line)")
    parser.add_argument("--batch_response_file", type=str, default=None,
                        help="Batch response JSONL to process")
    parser.add_argument("--upload_batch", action="store_true",
                        help="Upload batch to API for processing")
    parser.add_argument("--batch_size", type=int, default=5000,
                        help="Prompts per batch file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only_leaf_boxes", action="store_true", default=True,
                        help="Only keep leaf bounding boxes (default: True)")
    parser.add_argument("--no_leaf_filter", action="store_true",
                        help="Disable leaf-box filtering (keep all boxes)")
    parser.add_argument("--force_reprocess", action="store_true",
                        help="Re-process already-processed examples")
    parser.add_argument("--reference_image", type=str, default=None,
                        help="Path to reference screenshot image")
    parser.add_argument("--persona_cache", type=str, default=None,
                        help="JSON file tracking used personas (prevents repeats)")

    args = parser.parse_args()
    if args.no_leaf_filter:
        args.only_leaf_boxes = False
    generator = GroundingGenerator(args)

    if args.mode == "demo":
        result = generator.generate_single(args.context, reference_image=args.reference_image)
        if result:
            print(f"\nGeneration successful!")
            print(f"  ID:         {result['id']}")
            print(f"  Platform:   {result['platform']}")
            print(f"  Dimensions: {result['dimensions']}")
        else:
            sys.exit(1)

    elif args.mode == "batch_text":
        if not args.batch_input_file:
            parser.error("--batch_input_file is required for batch_text mode")
        with open(args.batch_input_file, "r", encoding="utf-8") as f:
            contexts = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(contexts)} contexts from {args.batch_input_file}")
        batch_files = generator.generate_batch_prompts(
            contexts, batch_size=args.batch_size, upload=args.upload_batch,
        )
        print(f"Generated batch files: {batch_files}")

    elif args.mode == "batch_image":
        if not args.batch_input_file:
            parser.error("--batch_input_file is required for batch_image mode")
        with open(args.batch_input_file, "r", encoding="utf-8") as f:
            image_files = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(image_files)} image paths from {args.batch_input_file}")
        batch_files = generator.generate_batch_prompts(
            image_files, batch_size=args.batch_size, upload=args.upload_batch,
            image_mode=True,
        )
        print(f"Generated batch files: {batch_files}")

    elif args.mode == "batch_process":
        if not args.batch_response_file:
            parser.error("--batch_response_file is required for batch_process mode")
        generator.process_batch_responses(
            args.batch_response_file, skip_processed=not args.force_reprocess,
        )


if __name__ == "__main__":
    main()
