"""Évalue les légendes Flickr8k avec CLIPScore et produit les figures."""

import argparse
import gc
import os
from pathlib import Path

import pandas as pd


def parse_args():
    """Construit les options de ligne de commande avec des chemins du dépôt."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Calcule CLIPScore pour les CSV de légendes du benchmark."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=root / "data" / "flickr8k" / "images",
        help="Dossier contenant les images Flickr8k nommées comme image_id.",
    )
    parser.add_argument(
        "--captions-dir",
        type=Path,
        default=root / "results",
        help="Dossier contenant captions_<modèle>_<précision>.csv.",
    )
    parser.add_argument(
        "--benchmark-csv",
        type=Path,
        default=root / "results" / "vlm_benchmark.csv",
        help="Mesures VRAM et temps du benchmark.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "results" / "quality.csv",
        help="CSV récapitulatif produit au fil de l'évaluation.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=root / "results" / "figures",
        help="Dossier des figures produites.",
    )
    parser.add_argument(
        "--clip-model",
        default="openai/clip-vit-base-patch16",
        help="Identifiant Hugging Face du modèle CLIP de référence.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Nombre d'images traitées ensemble (réduire en cas de manque de VRAM).",
    )
    parser.add_argument(
        "--examples",
        type=int,
        default=3,
        help="Nombre d'exemples inclus dans la grille visuelle.",
    )
    return parser.parse_args()


def atomic_write_csv(frame, path):
    """Écrit d'abord un fichier temporaire pour préserver le dernier CSV valide."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def load_clip_model(model_name):
    """Charge une seule fois CLIP, en fp16 sur GPU et fp32 sur CPU."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name, torch_dtype=dtype)
    model.to(device)
    model.eval()
    return model, processor, device, dtype


def score_batch(images, captions, model, processor, device, dtype):
    """Retourne la similarité cosinus image-texte, sur l'échelle 0–100."""
    import torch
    import torch.nn.functional as functional

    image_inputs = processor(images=images, return_tensors="pt")
    text_inputs = processor(
        text=captions,
        padding=True,
        truncation=True,
        max_length=77,
        return_tensors="pt",
    )
    pixel_values = image_inputs["pixel_values"].to(device=device, dtype=dtype)
    input_ids = text_inputs["input_ids"].to(device)
    attention_mask = text_inputs["attention_mask"].to(device)

    with torch.inference_mode():
        image_features = model.get_image_features(pixel_values=pixel_values)
        text_features = model.get_text_features(
            input_ids=input_ids, attention_mask=attention_mask
        )
        image_features = functional.normalize(image_features.float(), dim=-1)
        text_features = functional.normalize(text_features.float(), dim=-1)
        scores = (image_features * text_features).sum(dim=-1) * 100
    return scores.cpu().tolist()


def load_caption_files(captions_dir, benchmark):
    """Lit les légendes et vérifie que les six configurations sont présentes."""
    caption_files = sorted(captions_dir.glob("captions_*.csv"))
    if not caption_files:
        raise FileNotFoundError(
            f"Aucun fichier captions_*.csv trouvé dans {captions_dir}"
        )

    expected = set(zip(benchmark["model"], benchmark["precision"]))
    found = set()
    captions_by_config = {}
    for path in caption_files:
        stem = path.stem.removeprefix("captions_")
        model_name, separator, precision = stem.rpartition("_")
        if not separator:
            raise ValueError(f"Nom de CSV inattendu : {path.name}")
        key = (model_name, precision)
        if key in captions_by_config:
            raise ValueError(f"Configuration dupliquée dans les CSV : {key}")

        frame = pd.read_csv(path)
        required_columns = {"image_id", "caption"}
        if not required_columns.issubset(frame.columns):
            raise ValueError(
                f"{path.name} doit contenir les colonnes image_id et caption."
            )
        frame = frame[["image_id", "caption"]].dropna()
        frame["image_id"] = frame["image_id"].astype(str)
        frame["caption"] = frame["caption"].astype(str).str.strip()
        if frame.empty or frame["caption"].eq("").any():
            raise ValueError(f"{path.name} contient des légendes vides.")
        if frame["image_id"].duplicated().any():
            raise ValueError(f"{path.name} contient des image_id dupliqués.")
        captions_by_config[key] = frame
        found.add(key)

    if found != expected:
        missing = sorted(expected - found)
        extra = sorted(found - expected)
        raise ValueError(
            f"Les configurations des légendes ne correspondent pas au benchmark. "
            f"Absentes : {missing}; en trop : {extra}"
        )
    reference_ids = set(next(iter(captions_by_config.values()))["image_id"])
    for key, frame in captions_by_config.items():
        if set(frame["image_id"]) != reference_ids:
            raise ValueError(
                f"Les configurations doivent couvrir les mêmes images : {key}"
            )
    return captions_by_config


def load_score_cache(cache_path):
    """Charge les scores déjà sauvegardés, s'ils existent."""
    if not cache_path.exists():
        return {}
    cache = pd.read_csv(cache_path)
    required = {"image_id", "caption", "clipscore"}
    if not required.issubset(cache.columns):
        raise ValueError(f"Cache CLIPScore invalide : {cache_path}")
    return {
        row.image_id: (row.caption, float(row.clipscore))
        for row in cache.itertuples(index=False)
    }


def evaluate_configuration(
    key, captions, images_dir, captions_dir, model, processor, device, dtype, batch_size
):
    """Calcule ou reprend les scores d'une configuration, en sauvegardant par lot."""
    from PIL import Image

    model_name, precision = key
    cache_path = captions_dir / f"clipscore_{model_name}_{precision}.csv"
    cached = load_score_cache(cache_path)
    todo = [
        row
        for row in captions.itertuples(index=False)
        if row.image_id not in cached or cached[row.image_id][0] != row.caption
    ]

    for start in range(0, len(todo), batch_size):
        batch_rows = todo[start : start + batch_size]
        images = []
        for row in batch_rows:
            image_path = images_dir / row.image_id
            if not image_path.is_file():
                raise FileNotFoundError(f"Image introuvable : {image_path}")
            with Image.open(image_path) as image:
                images.append(image.convert("RGB"))

        batch_scores = score_batch(
            images,
            [row.caption for row in batch_rows],
            model,
            processor,
            device,
            dtype,
        )
        for row, score in zip(batch_rows, batch_scores):
            cached[row.image_id] = (row.caption, score)
        atomic_write_csv(
            pd.DataFrame(
                [
                    {"image_id": image_id, "caption": caption, "clipscore": score}
                    for image_id, (caption, score) in sorted(cached.items())
                ]
            ),
            cache_path,
        )
        print(
            f"{model_name}/{precision} : "
            f"{min(start + len(batch_rows), len(todo))}/{len(todo)} nouvelles images"
        )

    return [cached[row.image_id][1] for row in captions.itertuples(index=False)]


def save_quality_figures(quality, captions_by_config, images_dir, figures_dir, count):
    """Produit les comparaisons CLIPScore/VRAM, CLIPScore/temps et la grille."""
    import matplotlib.pyplot as plt
    from PIL import Image

    figures_dir.mkdir(parents=True, exist_ok=True)
    labels = quality["model"] + " " + quality["precision"]

    for metric, filename, x_label in (
        ("vram_peak_gb", "quality_vs_vram.png", "VRAM maximale (Go)"),
        ("avg_time_s", "quality_vs_time.png", "Temps moyen par image (s)"),
    ):
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.scatter(quality[metric], quality["clipscore_mean"])
        for index, label in enumerate(labels):
            axis.annotate(
                label,
                (quality.loc[index, metric], quality.loc[index, "clipscore_mean"]),
                xytext=(5, 5),
                textcoords="offset points",
            )
        axis.set_xlabel(x_label)
        axis.set_ylabel("CLIPScore moyen (similarité cosinus × 100)")
        axis.set_title("Qualité des légendes selon " + x_label.lower())
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(figures_dir / filename, dpi=160)
        plt.close(figure)

    first_config = next(iter(captions_by_config.values()))
    image_ids = first_config["image_id"].head(count).tolist()
    configurations = list(captions_by_config)
    figure, axes = plt.subplots(
        len(image_ids),
        len(configurations) + 1,
        figsize=(3.0 * (len(configurations) + 1), 3.2 * len(image_ids)),
        squeeze=False,
    )
    column_titles = ["Image"] + [
        f"{model_name}\n{precision}" for model_name, precision in configurations
    ]
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title)

    for row_index, image_id in enumerate(image_ids):
        with Image.open(images_dir / image_id) as image:
            axes[row_index, 0].imshow(image.convert("RGB"))
        axes[row_index, 0].set_ylabel(image_id, rotation=0, labelpad=45, va="center")
        for column, key in enumerate(configurations, start=1):
            caption_rows = captions_by_config[key].set_index("image_id")
            axes[row_index, column].text(
                0.02,
                0.98,
                caption_rows.loc[image_id, "caption"],
                ha="left",
                va="top",
                wrap=True,
                transform=axes[row_index, column].transAxes,
            )
        for axis in axes[row_index]:
            axis.set_xticks([])
            axis.set_yticks([])
            if row_index > 0:
                axis.set_title("")
    figure.tight_layout()
    figure.savefig(figures_dir / "caption_examples.png", dpi=160)
    plt.close(figure)


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size doit être supérieur à zéro.")
    if args.examples < 1:
        raise ValueError("--examples doit être supérieur à zéro.")

    benchmark = pd.read_csv(args.benchmark_csv)
    required_benchmark_columns = {
        "model",
        "precision",
        "vram_peak_gb",
        "avg_time_s",
    }
    if not required_benchmark_columns.issubset(benchmark.columns):
        raise ValueError(
            f"{args.benchmark_csv} doit contenir les colonnes "
            f"{sorted(required_benchmark_columns)}."
        )
    if benchmark.duplicated(["model", "precision"]).any():
        raise ValueError("Le CSV benchmark contient des configurations dupliquées.")

    captions_by_config = load_caption_files(args.captions_dir, benchmark)
    all_image_ids = set()
    for captions in captions_by_config.values():
        all_image_ids.update(captions["image_id"])
    missing_images = [
        image_id for image_id in all_image_ids if not (args.images_dir / image_id).is_file()
    ]
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} images manquent dans {args.images_dir}; "
            f"premières absentes : {sorted(missing_images)[:5]}"
        )

    model, processor, device, dtype = load_clip_model(args.clip_model)
    completed = {}
    try:
        for row in benchmark.itertuples(index=False):
            key = (row.model, row.precision)
            scores = evaluate_configuration(
                key,
                captions_by_config[key],
                args.images_dir,
                args.captions_dir,
                model,
                processor,
                device,
                dtype,
                args.batch_size,
            )
            completed[key] = {
                "model": row.model,
                "precision": row.precision,
                "n_images": len(scores),
                "vram_peak_gb": row.vram_peak_gb,
                "avg_time_s": row.avg_time_s,
                "clipscore_mean": sum(scores) / len(scores),
            }
            quality = pd.DataFrame(completed.values())
            atomic_write_csv(quality, args.output)
            print(
                f"Terminé : {row.model}/{row.precision}, "
                f"CLIPScore moyen = {completed[key]['clipscore_mean']:.3f}"
            )
    finally:
        del model, processor
        gc.collect()

    quality = pd.read_csv(args.output)
    save_quality_figures(
        quality,
        captions_by_config,
        args.images_dir,
        args.figures_dir,
        args.examples,
    )
    print(f"Résultats sauvegardés dans {args.output}")
    print(f"Figures sauvegardées dans {args.figures_dir}")


if __name__ == "__main__":
    main()
