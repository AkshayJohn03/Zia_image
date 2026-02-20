import torch
from diffusers import AutoencoderTiny
from transformers import CLIPTextModelWithProjection, CLIPTokenizer
from PIL import Image
import torchvision.transforms as T

class Compressor:
    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        print("Loading TAESD (for 16x16 latents)...")
        self.taesd = AutoencoderTiny.from_pretrained("madebyollin/taesd").to(self.device)
        self.taesd.eval()
        
        print(f"Loading DistilCLIP to {self.device}...")
        # We use a standard CLIP text model with projection that outputs a 512-dim vector natively
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.text_encoder = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        self.text_encoder.eval()

        self.transform = T.Compose([
            T.Resize((128, 128)),
            T.ToTensor(),
            T.Normalize([0.5], [0.5]) # [-1, 1] range scaling
        ])
        
    @torch.no_grad()
    def compress(self, image: Image.Image, prompt: str = ""):
        # Convert image to Tensor
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Get Latent (TAESD)
        # Scale factor is 0.18215 like standard SD VAE
        latents = self.taesd.encode(image_tensor).latents
        latents = latents * 0.18215
        
        # Get Text Embedding
        text_inputs = self.tokenizer(prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(self.device)
        outputs = self.text_encoder(text_inputs.input_ids)
        # Extract the projected 512-dim text embedding
        text_embedding = outputs.text_embeds # [1, 512]
        
        # We strip the batch dimension so we save raw single shape inside the .pt
        return latents.squeeze(0).cpu(), text_embedding.squeeze(0).cpu()

if __name__ == "__main__":
    # Test
    c = Compressor()
    img = Image.new('RGB', (128, 128), color='black')
    l, t = c.compress(img, "A black square")
    print(f"Latent Shape: {l.shape}")
    print(f"Text Embed Shape: {t.shape}")
