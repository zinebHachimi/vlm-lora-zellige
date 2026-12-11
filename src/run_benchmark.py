# Ce fichier lance UNE configuration (un modèle + une précision)
# sur toutes les images, puis enregistre les légendes et les mesures.

import gc
import os
import time

import pandas as pd
import torch
from PIL import Image

from vlm_captioner import load_vlm, caption_image


def run_one(model_name, model_id, precision, image_paths, cfg, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)

    # On remet la mesure de mémoire à zéro avant de commencer
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model, processor = load_vlm(model_id, precision)
    size = cfg["image_size"]

    def open_image(path):
        # Même taille pour toutes les images : comparaison équitable
        return Image.open(path).convert("RGB").resize((size, size))

    # Un premier essai "à blanc" : le premier appel est toujours plus lent,
    # on ne veut pas qu'il fausse la mesure du temps.
    caption_image(model, processor, open_image(image_paths[0]),
                  cfg["prompt"], cfg["max_new_tokens"])

    rows = []
    for path in image_paths:
        image = open_image(path)
        start = time.time()
        caption = caption_image(model, processor, image,
                                cfg["prompt"], cfg["max_new_tokens"])
        torch.cuda.synchronize()          # attend que le GPU ait fini
        rows.append({
            "image_id": os.path.basename(path),
            "caption": caption,
            "time_s": round(time.time() - start, 3),
        })

    # Mémoire maximale utilisée par le GPU, en Go
    peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3

    # Un fichier de légendes par configuration
    df = pd.DataFrame(rows)
    df.to_csv(f"{out_dir}/captions_{model_name}_{precision}.csv", index=False)

    summary = {
        "model": model_name,
        "precision": precision,
        "n_images": len(rows),
        "vram_peak_gb": round(peak_gb, 2),
        "avg_time_s": round(df["time_s"].mean(), 3),
    }

    # On libère la mémoire avant la configuration suivante
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return summary