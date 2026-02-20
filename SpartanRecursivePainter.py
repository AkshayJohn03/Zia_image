import torch
import torch.nn as nn

class SpartanRecursivePainter(nn.Module):
    def __init__(self, latent_channels=4, embed_dim=256, text_dim=512):
        super().__init__()
        # Total Params: ~7.8M
        self.embed_dim = embed_dim
        
        # Maps the 4-channel latent to our internal processing dimension
        self.latent_in = nn.Conv2d(latent_channels, embed_dim, kernel_size=1)
        
        # Project Text + Iteration (512 + 1) -> embed_dim (256)
        self.text_iter_proj = nn.Linear(text_dim + 1, embed_dim)
        
        # The "Brain" - A Recursive Residual Block
        self.worker = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1),
            nn.GroupNorm(8, embed_dim),
            nn.SiLU(),
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1),
            nn.GroupNorm(8, embed_dim)
        )
        
        self.latent_out = nn.Conv2d(embed_dim, latent_channels, kernel_size=1)

    def forward(self, canvas, text_embedding, iterations=15):
        # text_embedding: [Batch, 512]
        # canvas: [Batch, 4, 16, 16]
        
        for i in range(iterations):
            # Step 1: Inject Text & Iteration Knowledge
            # Normalize iteration step
            iter_norm = torch.full((text_embedding.shape[0], 1), i / float(iterations), device=canvas.device)
            # Concat text and iteration
            text_iter = torch.cat([text_embedding, iter_norm], dim=1) # [Batch, 513]
            cond_embed = self.text_iter_proj(text_iter).view(-1, self.embed_dim, 1, 1) # [Batch, 256, 1, 1]
            
            x = self.latent_in(canvas)
            x = x + cond_embed 
            
            # Step 2: Recursive Processing
            residual = x
            x = self.worker(x)
            x = x + residual # Skip connection to prevent vanishing gradients
            
            # Step 3: Update Canvas
            delta = self.latent_out(x)
            canvas = canvas + (delta * 0.1) # The "Learning Rate" of the brush
            
        return canvas