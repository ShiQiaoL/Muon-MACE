"""Shared explicit data/output locations for standalone figure scripts."""
import argparse
from pathlib import Path


def figure_paths(figure_name):
    parser = argparse.ArgumentParser(description=f"Reproduce {figure_name} from verified paper data")
    parser.add_argument("--data-root", type=Path, required=True,
                        help="extracted Hugging Face paper artifact directory")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    data = args.data_root.resolve() / "figures" / figure_name / "data"
    if not data.is_dir():
        parser.error(f"Missing figure data: {data}; run mace_muon_download first")
    return data, args.output_root.resolve() / figure_name
