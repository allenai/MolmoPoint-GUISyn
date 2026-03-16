"""
CLI entry point for grounding bbox annotation.

Usage:
  # Annotate one example interactively
  python annotate.py --mode demo --example_dir ./output/data/grounding-xxx

  # Auto-discover all unannotated examples and submit a batch job
  python annotate.py --mode batch --discover --upload_batch

  # Submit batch for a specific list of example directories
  python annotate.py --mode batch --batch_input_file examples.txt --upload_batch

  # Process downloaded batch results
  python annotate.py --mode batch_process --batch_response_file results.jsonl
"""

import os
import sys
import argparse

from pipeline import GroundingAnnotator


def main():
    parser = argparse.ArgumentParser(
        description="Annotate grounding bboxes with names and interaction intents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--model_name", type=str, default="claude-sonnet-4-6",
                        help="LLM model name (must contain 'gpt' or 'claude')")
    parser.add_argument("--openai_api_key", type=str, default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--anthropic_api_key", type=str, default=os.getenv("ANTHROPIC_API_KEY"))
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="Root output directory (same as used for generation)")
    parser.add_argument("--data_folder", type=str, default="data",
                        help="Subdirectory under output_dir containing examples")
    parser.add_argument("--mode", type=str,
                        choices=["demo", "batch", "batch_process"], default="demo",
                        help="demo: single example; batch: submit batch; batch_process: process results")

    # Demo mode
    parser.add_argument("--example_dir", type=str, default=None,
                        help="(demo) Full path to a single example directory")
    parser.add_argument("--example_id", type=str, default=None,
                        help="(demo) Example directory name under output_dir/data_folder/")

    # Batch submission
    parser.add_argument("--batch_input_file", type=str, default=None,
                        help="(batch) Text file with one example directory path per line")
    parser.add_argument("--discover", action="store_true",
                        help="(batch) Auto-discover all unannotated examples")
    parser.add_argument("--upload_batch", action="store_true",
                        help="(batch) Upload batch to API immediately")
    parser.add_argument("--batch_size", type=int, default=1000,
                        help="Max requests per JSONL chunk")

    # Batch processing
    parser.add_argument("--batch_response_file", type=str, default=None,
                        help="(batch_process) Downloaded batch results JSONL")
    parser.add_argument("--force_reprocess", action="store_true",
                        help="(batch_process) Re-annotate even if annotated_bboxes.json exists")

    args = parser.parse_args()
    annotator = GroundingAnnotator(args)

    if args.mode == "demo":
        example_dir = args.example_dir
        if not example_dir and args.example_id:
            example_dir = os.path.join(args.output_dir, args.data_folder, args.example_id)
        if not example_dir:
            parser.error("--example_dir or --example_id is required for demo mode")

        result = annotator.annotate_single(example_dir)
        if result:
            n = sum(1 for b in result if "name" in b)
            print(f"\nDone: {n}/{len(result)} elements annotated")
        else:
            sys.exit(1)

    elif args.mode == "batch":
        example_dirs = []

        if args.discover:
            data_root = os.path.join(args.output_dir, args.data_folder)
            if not os.path.isdir(data_root):
                parser.error(f"Data root not found: {data_root}")
            for name in sorted(os.listdir(data_root)):
                d = os.path.join(data_root, name)
                if not os.path.isdir(d):
                    continue
                if os.path.exists(os.path.join(d, "annotated_bboxes.json")):
                    continue
                if os.path.exists(os.path.join(d, f"{name}_bboxes.json")):
                    example_dirs.append(d)
            print(f"Discovered {len(example_dirs)} unannotated examples")

        if args.batch_input_file:
            data_root = os.path.join(args.output_dir, args.data_folder)
            with open(args.batch_input_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if os.path.isdir(line):
                        example_dirs.append(line)
                    else:
                        d = os.path.join(data_root, line)
                        if os.path.isdir(d):
                            example_dirs.append(d)
                        else:
                            print(f"Warning: cannot resolve '{line}' -- skipping")

        # Deduplicate
        seen = set()
        example_dirs = [d for d in example_dirs if not (d in seen or seen.add(d))]

        if not example_dirs:
            parser.error("No example directories found. Use --batch_input_file and/or --discover.")

        print(f"Submitting {len(example_dirs)} examples for annotation")
        batch_files = annotator.generate_batch_prompts(
            example_dirs, batch_size=args.batch_size, upload=args.upload_batch,
        )
        print(f"Generated batch files: {batch_files}")

    elif args.mode == "batch_process":
        if not args.batch_response_file:
            parser.error("--batch_response_file is required for batch_process mode")
        annotator.process_batch_responses(
            args.batch_response_file, skip_processed=not args.force_reprocess,
        )


if __name__ == "__main__":
    main()
