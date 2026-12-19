from pathlib import Path


def resolve_kaggle_inputs(config, regions, mount=Path("/kaggle/input")):
    """Locate missing default halo exports without replacing custom paths."""
    if not mount.is_dir():
        return
    gedi, sentinel = config.gedi_folder, config.sentinel_folder
    if isinstance(gedi, str) or isinstance(sentinel, str):
        return
    for region in regions:
        zone = config.region_subdirs.get(region, region)
        export = f"{zone}_2019_cloud20_halo32"
        default = Path("data") / export
        if (Path(gedi[region]), Path(sentinel[region])) != (default / "GEDI", default / "Sentinel"):
            continue

        def complete(root):
            return all((root / kind / zone).is_dir() for kind in ("GEDI", "Sentinel"))

        if complete(default):
            continue
        matches = sorted(
            folder.parent for folder in mount.rglob("GEDI")
            if complete(folder.parent)
            and any(part.replace("-", "_") == export for part in folder.relative_to(mount).parts)
        )
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one {export} under {mount}, found {matches}. "
                f"Attach the extracted dataset with GEDI/{zone} and Sentinel/{zone}, "
                f"or set dataset.gedi_folder.{region} and dataset.sentinel_folder.{region} "
                f"to their respective parent folders."
            )
        root = matches[0]
        print(f"Using {region} from {root}", flush=True)
        gedi[region] = str(root / "GEDI")
        sentinel[region] = str(root / "Sentinel")
