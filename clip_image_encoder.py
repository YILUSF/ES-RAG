# clip_image_encoder.py
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch


class CLIPEncoder:
    def __init__(self, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch32"
        ).to(device)

        self.processor = CLIPProcessor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )

        self.model.eval()
        self.embedding_dim = self.model.config.projection_dim  # 512

    @torch.no_grad()
    def encode_image(self, pil_image: Image.Image):
        inputs = self.processor(
            images=pil_image,
            return_tensors="pt"
        ).to(self.device)

        feat = self.model.get_image_features(**inputs)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat[0].cpu().numpy()

    @torch.no_grad()
    def encode_text(self, text: str):
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)

        feat = self.model.get_text_features(**inputs)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat[0].cpu().numpy()

    # 向后兼容：你现有代码不用改
    def __call__(self, pil_image: Image.Image):
        return self.encode_image(pil_image)
