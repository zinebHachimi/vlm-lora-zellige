# Ce fichier contient deux fonctions simples :
#   1. load_vlm()      : charge un VLM dans la précision voulue
#   2. caption_image() : demande au VLM de décrire une image

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


def load_vlm(model_id, precision):
    """Charge le modèle. precision = 'fp16', '8bit' ou '4bit'."""

    # La quantification réduit la taille des nombres du modèle
    # pour qu'il prenne moins de mémoire GPU.
    if precision == "fp16":
        quant = None                                   # modèle normal
    elif precision == "8bit":
        quant = BitsAndBytesConfig(load_in_8bit=True)  # nombres sur 8 bits
    elif precision == "4bit":
        quant = BitsAndBytesConfig(
            load_in_4bit=True,                         # nombres sur 4 bits
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        raise ValueError("precision doit être fp16, 8bit ou 4bit")

    # Le processor prépare l'image et le texte pour le modèle
    processor = AutoProcessor.from_pretrained(model_id)

    # device_map="auto" place le modèle sur le GPU automatiquement
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.float16,
        quantization_config=quant,
        device_map="auto",
    )
    model.eval()  # mode inférence : pas d'entraînement
    return model, processor


def caption_image(model, processor, image, prompt, max_new_tokens=60):
    """Retourne la légende d'une image PIL."""

    # On construit la conversation : une image + une consigne texte
    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": prompt}],
    }]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)

    # On transforme image + texte en tenseurs, puis on les envoie sur le GPU
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    inputs = inputs.to(model.device, torch.float16)

    # do_sample=False : la même image donne toujours la même légende
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    # On ne garde que les mots nouveaux (pas la consigne de départ)
    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()