"""Generate one FramePack-F1 video with the frozen TRAC schedules."""
import argparse
from pathlib import Path

from common import add_runtime, fresh_directory, run_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime(parser)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image_path", type=Path, required=True)
    args = parser.parse_args()
    image = args.image_path.expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(image)
    out = fresh_directory(args.out_dir)
    job = {"index": 0, "name": "sample", "prompt": args.prompt,
           "image_path": str(image), "seed": 1024}
    run_backend(args, [job], out)


if __name__ == "__main__":
    main()
