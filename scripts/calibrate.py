"""Compute and plot calibration curves for ResMatching inference results.

Usage:
    uv run python scripts/calibrate.py ccp --results-dir data/ccp
    uv run python scripts/calibrate.py er --paper-result
    uv run python scripts/calibrate.py mt --results-dir data/mt --output calibration.pdf
"""

from pathlib import Path
from typing import Annotated, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import typer
from tifffile import imread, TiffFile
from tqdm import tqdm

from resmatching.calibration import Calibration, plot_calibration
from resmatching.datasets.data_norm import normalize

SUBSETS = ["ccp", "er", "factin", "mt", "mt_noisy"]

app = typer.Typer()


def _load_split(
    results_dir: Path,
    data_dir: Path,
    subset: str,
    folder: str,
    n_samples: int,
    device: torch.device,
    paper_result: bool = False,
):
    """Load predictions and GT for one split (val or test).

    Returns pred (N, H, W, 1), std (N, H, W, 1), target (N, H, W, 1).
    """
    suffix = "result_samples" if paper_result else "results"
    results_path = results_dir / f"{folder}_{suffix}"
    data_path = data_dir / folder

    image_files = sorted(f for f in results_path.iterdir() if f.suffix == ".tif")
    if not image_files:
        raise ValueError(f"No .tif files found in {results_path}")

    pred_list, std_list, target_list = [], [], []
    for result_file in tqdm(image_files, desc=folder, leave=False):
        # Paper stacks contain final samples; inference stacks also have ODE steps.
        with TiffFile(result_file) as tif:
            image = tif.asarray()
        if image.ndim not in (3, 4) or image.shape[0] < n_samples:
            raise ValueError(
                f"{result_file}: expected at least {n_samples} samples in a "
                f"(samples, H, W) or (samples, steps, H, W) stack; got {image.shape}"
            )
        samples = image[:n_samples]
        if samples.ndim == 4:
            samples = samples[:, -1]
        samples = normalize(samples.astype("float32"), subset, channel=0)
        # GT: channel 0 of the original tif, normalized
        raw = imread(data_path / result_file.name).astype("float32")
        gt = normalize(raw[0:1], subset, channel=0).squeeze(0)  # (H, W)

        mmse = np.mean(samples, axis=0, keepdims=True)  # (1, H, W)

        samples_t = torch.tensor(samples, device=device)
        std = torch.std(samples_t, dim=0, keepdim=True).cpu().numpy()  # (1, H, W)

        pred_list.append(mmse)
        std_list.append(std)
        target_list.append(gt[np.newaxis])  # (1, H, W)

    # Stack and add channel dim for Calibration (expects shape N, H, W, C)
    pred = np.concatenate(pred_list, axis=0)[..., np.newaxis]
    std = np.concatenate(std_list, axis=0)[..., np.newaxis]
    target = np.concatenate(target_list, axis=0)[..., np.newaxis]
    return pred, std, target


@app.command()
def calibrate(
    subset: Annotated[
        str, typer.Argument(help=f"Dataset subset. One of: {SUBSETS}")
    ],
    results_dir: Annotated[
        Optional[Path],
        typer.Option(
            help="Results root. Defaults to <data_dir>/<subset>, or its paper_result_samples directory with --paper-result."
        ),
    ] = None,
    data_dir: Annotated[
        Path, typer.Option(help="Root data directory containing subset folders.")
    ] = Path("data"),
    output: Annotated[
        Optional[Path],
        typer.Option(
            help="Path for the output PDF. Defaults to <results_dir>/calibration.pdf."
        ),
    ] = None,
    n_samples: Annotated[
        int, typer.Option(help="Number of posterior samples to use for MMSE/std.")
    ] = 50,
    num_bins: Annotated[
        int, typer.Option(help="Number of bins for calibration stats.")
    ] = 50,
    paper_result: Annotated[
        bool,
        typer.Option(
            "--paper-result", "--paper-results",
            help="Calibrate saved paper stacks in val_result_samples/ and test_result_samples/.",
        ),
    ] = False,
):
    if subset not in SUBSETS:
        typer.echo(f"Error: subset must be one of {SUBSETS}", err=True)
        raise typer.Exit(1)

    if n_samples < 2:
        raise typer.BadParameter("must be at least 2 for standard deviation", param_hint="--n-samples")
    if num_bins < 2:
        raise typer.BadParameter("must be at least 2", param_hint="--num-bins")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subset_dir = data_dir / subset
    if results_dir is None:
        results_dir = subset_dir / "paper_result_samples" if paper_result else subset_dir
    if paper_result:
        archive_subset = "mtNoisy" if subset == "mt_noisy" else subset
        candidates = (results_dir, results_dir / f"{archive_subset}_test_val_result_samples")
        results_dir = next(
            (root for root in candidates if all(
                (root / f"{split}_result_samples").is_dir() for split in ("val", "test")
            )), results_dir
        )
    suffix = "result_samples" if paper_result else "results"
    for split in ("val", "test"):
        for path in (results_dir / f"{split}_{suffix}", subset_dir / split):
            if not path.is_dir():
                typer.echo(f"Error: directory not found: {path}", err=True)
                raise typer.Exit(1)
    if output is None:
        output = results_dir / "calibration.pdf"
    typer.echo(f"Using results: {results_dir}")

    typer.echo("Loading val split...")
    pred_val, std_val, target_val = _load_split(
        results_dir, subset_dir, subset, "val", n_samples, device, paper_result
    )

    typer.echo("Loading test split...")
    pred_test, std_test, target_test = _load_split(
        results_dir, subset_dir, subset, "test", n_samples, device, paper_result
    )

    # Fit calibration factors on val
    typer.echo("Fitting calibration on val...", nl=False)
    calib = Calibration(num_bins=num_bins)
    _, factors = calib.get_calibrated_factor_for_stdev(pred_val, std_val, target_val)
    typer.echo(" done")

    scaled_std_test = np.clip(
        std_test * factors["scalar"] + factors["offset"], a_min=0, a_max=None
    )

    typer.echo("Computing test stats...", nl=False)
    calib_test = Calibration(num_bins=num_bins)
    stats_test = calib_test.compute_stats(pred_test, scaled_std_test, target_test)
    stats_test_unscaled = Calibration(num_bins=num_bins).compute_stats(
        pred_test, std_test, target_test
    )
    typer.echo(" done")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.set_title(f"{subset.upper()} Calibration", fontsize=18, fontweight="bold")
    plot_calibration(
        ax,
        "ResMatching (scaled)",
        stats_test,
        show_identity=True,
        scaling_factor=factors["scalar"].item(),
        offset=factors["offset"].item(),
    )
    plot_calibration(ax, "ResMatching (unscaled)", stats_test_unscaled)

    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    typer.echo(f"Saved calibration plot to {output}")


if __name__ == "__main__":
    app()
