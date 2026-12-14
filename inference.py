"""Generate one video with the frozen TRAC configuration."""
import argparse
from pathlib import Path

from trac_config import add_schedules, fresh_directory, generate_jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--offload", action="store_true")
    add_schedules(parser)
    args = parser.parse_args()
    out = fresh_directory(args.out_dir)
    job = {"job_index": 0, "dim": "single", "prompt_index_in_dim": 0,
           "prompt": args.prompt, "naming_prompt": args.prompt,
           "out_path": str(out / "video.mp4")}
    generate_jobs(args, [job], out)


if __name__ == "__main__":
    main()
