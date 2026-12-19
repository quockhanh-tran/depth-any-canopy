"""Train a pixelwise Sentinel-2 baseline with the Depth Any Canopy test report."""
from pathlib import Path
from uuid import uuid4

import numpy as np

from evaluate_rh98 import write_test_report
from halo import crop_core
from prediction_map import resolve_prediction_layouts


def pixels(dataset):
    for sample in dataset:
        target = np.asarray(sample["mask"])
        shape = target.shape[-2:]
        target = target.reshape(shape)
        image = crop_core(np.asarray(sample["image"]), shape, dataset.input_halo)
        valid = np.asarray(sample["mangrove_mask"]) & np.isfinite(target)
        valid &= np.isfinite(image).all(axis=0)
        key = sample["zone"], sample["sample_id"]
        yield key, shape, np.flatnonzero(valid), image[:, valid].T, target[valid]


def fit_forest(dataset, params, min_depth, max_depth):
    features, targets = [], []
    for _, _, _, x, y in pixels(dataset):
        if len(y):
            features.append(x)
            targets.append(y)
    if not targets:
        raise ValueError("No valid mangrove pixels with GEDI heights in the training split")
    x = np.concatenate(features)
    y = np.clip(np.concatenate(targets), min_depth, max_depth)
    del features, targets
    print(f"Fitting on {len(y):,} pixels with {x.shape[1]} bands", flush=True)
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(**params).fit(x, y)


def test_records_for_forest(model, dataset):
    records = {}
    for key, shape, indices, x, y in pixels(dataset):
        # The report clips normalized predictions and expects unclamped GEDI in metres.
        values = np.empty((len(y), 2), dtype=np.float32)
        if len(y):
            values[:, 0] = model.predict(x)
            values[:, 1] = y * dataset.max_height
        records[key] = shape, indices, values
    return records


def run(cfg):
    import joblib
    from main import make_data_module, training_regions
    from omegaconf import OmegaConf

    if cfg.dataset.all_train_data:
        raise ValueError("Set dataset.all_train_data=false to keep test patches held out")
    regions = training_regions(cfg.dataset.regions) if cfg.get("study_areas") is not None else None
    from kaggle_inputs import resolve_kaggle_inputs
    configured = cfg.dataset.regions
    if regions is None:
        regions = configured.split("-") if isinstance(configured, str) else configured
    resolve_kaggle_inputs(cfg.dataset, regions)
    data = make_data_module(cfg.dataset, regions)
    data.setup("fit")
    data.setup("test")
    layouts = resolve_prediction_layouts(data.test_dataset, data.prediction_layouts)
    model = fit_forest(data.train_dataset, cfg.forest, cfg.model.min_depth, cfg.model.max_depth)
    output = Path("evaluation_results/testset") / f"random_forest_{uuid4().hex}"
    output.mkdir(parents=True)
    print(f"Saving model and test report to {output.resolve()}", flush=True)
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    joblib.dump(model, output / "forest.joblib")
    records = test_records_for_forest(model, data.test_dataset)
    write_test_report(output, data.test_dataset, layouts, records)
    print((output / "evaluation_metrics.csv").read_text())


if __name__ == "__main__":
    import hydra

    hydra.main(config_path="configs", config_name="random_forest", version_base=None)(run)()
