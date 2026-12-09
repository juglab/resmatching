import os
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Optional

import numpy as np
import torch
from tifffile import imread, memmap
from tqdm import tqdm
import typer

from resmatching.datasets.data_norm import normalize, denormalize
from resmatching import CCFMUNet, odeint
from resmatching.utils import extract_patches_inner

warnings.filterwarnings("ignore")

SUBSETS = ["ccp", "er", "factin", "mt", "mt_noisy"]

app = typer.Typer()


@app.command()
def infer(
    subset: Annotated[str, typer.Argument(help=f"Dataset subset. One of: {SUBSETS}")],
    checkpoint: Annotated[Path, typer.Option(help="Path to model .pth checkpoint.")],
    data_dir: Annotated[
        Path, typer.Option(help="Root data directory containing subset folders.")
    ] = Path("data"),
    output_dir: Annotated[
        Optional[Path],
        typer.Option(
            help="Where to write results. Defaults to <data_dir>/<subset_folder>/<folder>_results/."
        ),
    ] = None,
    folders: Annotated[
        Optional[list[str]],
        typer.Option(
            help="Which split folders to run (e.g. test val). Default: test val."
        ),
    ] = None,
    n_samples: Annotated[
        int, typer.Option(help="Number of stochastic samples per image.")
    ] = 50,
    num_steps: Annotated[int, typer.Option(help="Number of ODE time steps.")] = 20,
    max_batch_size: Annotated[
        int, typer.Option(help="Max patches per ODE batch.")
    ] = 16,
    patch_size: Annotated[int, typer.Option(help="Patch size for tiling.")] = 128,
    crop_size: Annotated[int, typer.Option(help="Inner crop size per patch.")] = 64,
):
    if subset not in SUBSETS:
        typer.echo(f"Error: subset must be one of {SUBSETS}", err=True)
        raise typer.Exit(1)

    if n_samples < 1 or num_steps < 2 or max_batch_size < 1:
        raise typer.BadParameter("Require n-samples >= 1, num-steps >= 2, max-batch-size >= 1")
    if crop_size < 1 or patch_size < crop_size or patch_size % crop_size:
        raise typer.BadParameter("patch-size must be a positive multiple of crop-size")

    if folders is None:
        folders = ["test", "val"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CCFMUNet(
        dim=(2, 128, 128), num_channels=32, out_channels=1, num_res_blocks=1
    ).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    typer.echo(f"Loaded checkpoint: {checkpoint}")

    subset_dir = data_dir / subset
    ts = torch.linspace(0.0, 1.0, num_steps).to(device)

    for folder in folders:
        folder_dir = subset_dir / folder
        image_files = sorted(f for f in os.listdir(folder_dir) if f.endswith(".tif"))

        if output_dir is None:
            out = subset_dir / f"{folder}_results"
        else:
            out = output_dir / f"{folder}_results"
        out.mkdir(parents=True, exist_ok=True)

        for image_file in tqdm(image_files, desc=f"{folder}", unit="image"):
            img_path = folder_dir / image_file
            raw = imread(img_path).astype("float32")
            noisy_norm = normalize(raw[1:2], subset, channel=1)
            patches, coords = extract_patches_inner(
                noisy_norm, patch_size=patch_size, crop_size=crop_size
            )
            _write_predictions(
                model, patches, coords, noisy_norm.shape, out / image_file,
                subset, ts, device, n_samples, max_batch_size, crop_size,
            )


@torch.no_grad()
def _write_predictions(
    model, patches, coords, image_shape, output_path, subset, ts, device,
    n_samples, max_batch_size, crop_size,
):
    """Reconstruct one batch at a time into a disk-backed ImageJ stack."""
    _, height, width = image_shape
    # Keep incomplete outputs out of the metrics input directory's TIFF listing.
    with TemporaryDirectory(prefix=".inference-", dir=output_path.parent) as tmp:
        temporary_path = Path(tmp) / output_path.name
        prediction = memmap(
            temporary_path,
            shape=(n_samples, len(ts), height, width),
            dtype=np.float32,
            imagej=True,
            metadata={"axes": "TZYX"},
        )
        try:
            for sample in tqdm(range(n_samples), desc="samples", leave=False):
                for start in range(0, len(patches), max_batch_size):
                    condition = torch.from_numpy(
                        patches[start : start + max_batch_size]
                    ).to(device)
                    batch = torch.cat([torch.randn_like(condition), condition], dim=1)
                    traj, solver_states = odeint(
                        lambda t, x: model(t, x), batch, ts,
                        atol=1e-4, rtol=1e-4, method="euler", condition=1,
                    )
                    del solver_states
                    values = traj[:, :, 0].cpu().numpy()
                    for index, (top, left, row, col) in enumerate(
                        coords[start : start + max_batch_size]
                    ):
                        h = min(crop_size, height - row)
                        w = min(crop_size, width - col)
                        if h > 0 and w > 0:
                            prediction[sample, :, row : row + h, col : col + w] = (
                                denormalize(
                                    values[:, index, top : top + h, left : left + w],
                                    subset, channel=0,
                                )
                            )
                    del values, traj, batch, condition
                prediction.flush()
        finally:
            prediction.flush()
            prediction._mmap.close()
        temporary_path.replace(output_path)



if __name__ == "__main__":
    app()
