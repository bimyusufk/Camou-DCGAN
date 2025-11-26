import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models
import torchvision.utils as vutils
from PIL import Image
import numpy as np
import os
import time
import requests
from io import BytesIO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==============================================================================
# 1. ARCHITECTURE IMPORTS & SETUP
# ==============================================================================
try:
    from SaliconNet import SaliconNet
except ImportError:
    # Dummy placeholder just in case
    class SaliconNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = nn.Linear(1, 1)
        def forward(self, x_fine, x_coarse):
            return torch.randn(x_fine.size(0), 1, 640, 480)

try:
    from dcgan_camouflage import Generator
except ImportError:
    class Generator(nn.Module):
        def __init__(self, nz=100, ngf=64, nc=3):
            super(Generator, self).__init__()
            self.main = nn.Sequential(
                nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
                nn.BatchNorm2d(ngf * 8),
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf * 4),
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf * 2),
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf),
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
                nn.Tanh()
            )
        def forward(self, input):
            return self.main(input)

# ==============================================================================
# 2. DIFFERENTIABLE SALICON LOSS
# ==============================================================================
class SaliconLoss(nn.Module):
    def __init__(self, checkpoint_path, device):
        super(SaliconLoss, self).__init__()
        self.device = device
        self.model = SaliconNet()
        
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=device)
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                name = k.replace("module.", "") 
                new_state_dict[name] = v
            try:
                self.model.load_state_dict(new_state_dict)
                print("SALICON weights loaded successfully.")
            except Exception as e:
                print(f"Warning loading SALICON weights: {e}")
        else:
            print(f"Warning: Checkpoint {checkpoint_path} not found. Using random weights.")

        self.model.to(device)
        self.model.eval()

        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
        self.target_h, self.target_w = 480, 640

    def forward(self, image_tensor, mask_tensor):
        img_fine = F.interpolate(image_tensor, size=(self.target_h, self.target_w), mode='bilinear', align_corners=False)
        img_coarse = F.interpolate(image_tensor, size=(self.target_h // 2, self.target_w // 2), mode='bilinear', align_corners=False)
        
        x_fine = (img_fine - self.mean) / self.std
        x_coarse = (img_coarse - self.mean) / self.std
        
        logits = self.model(x_fine, x_coarse)
        saliency_map = torch.sigmoid(logits)
        
        mask_resized = F.interpolate(mask_tensor, size=(self.target_h, self.target_w), mode='nearest')
        masked_saliency = saliency_map * mask_resized
        mask_sum = mask_resized.sum() + 1e-6
        mean_saliency = masked_saliency.sum() / mask_sum
        
        return mean_saliency, saliency_map

# ==============================================================================
# 3. GRAM MATRIX LOSS (FIXED NORMALIZATION)
# ==============================================================================
class GramMatrixLoss(nn.Module):
    def __init__(self, device):
        super(GramMatrixLoss, self).__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features.to(device).eval()
        
        # Slicing VGG
        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        for x in range(4): # Layers 0-3 (Conv1_2)
            self.slice1.add_module(str(x), vgg[x])
        for x in range(4, 9): # Layers 4-8 (Conv2_2)
            self.slice2.add_module(str(x), vgg[x])
            
        for param in self.parameters():
            param.requires_grad = False
            
        # FIX: Register Normalization constants as buffers (part of model state)
        # This ensures inputs to VGG are in the correct range [-2, 2] instead of [0, 1]
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def get_gram_matrix(self, input):
        b, c, h, w = input.size()
        features = input.view(b, c, h * w)
        G = torch.bmm(features, features.transpose(1, 2)) 
        # Removing division by size to boost gradients for small patches
        # return G.div(c * h * w) 
        return G.div(c * h * w) # Keep division but we will boost weight outside

    def forward(self, generated_img, background_img):
        # Resize if necessary
        if generated_img.shape != background_img.shape:
            generated_img = F.interpolate(generated_img, size=background_img.shape[2:], mode='bilinear')

        # FIX: NORMALIZE INPUTS BEFORE VGG
        # VGG expects normalized data. Without this, gray pixels might cause dead RelU.
        gen_norm = (generated_img - self.mean) / self.std
        bg_norm = (background_img - self.mean) / self.std

        # Forward Pass
        gen_f1 = self.slice1(gen_norm)
        gen_f2 = self.slice2(gen_f1) 
        
        with torch.no_grad():
            bg_f1 = self.slice1(bg_norm)
            bg_f2 = self.slice2(bg_f1)
            
        gram_gen1 = self.get_gram_matrix(gen_f1)
        gram_bg1 = self.get_gram_matrix(bg_f1)
        gram_gen2 = self.get_gram_matrix(gen_f2)
        gram_bg2 = self.get_gram_matrix(bg_f2)
        
        loss = F.mse_loss(gram_gen1, gram_bg1) + F.mse_loss(gram_gen2, gram_bg2)
        return loss

# ==============================================================================
# 4. UTILITY FUNCTIONS
# ==============================================================================
def print_device_info():
    print("=" * 60)
    print("SISTEM MONITORING HARDWARE")
    print("=" * 60)
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"Status       : GPU (CUDA) AKTIF")
        print(f"Konfigurasi  : {device_count}x GPU")
        for i in range(device_count):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_mem = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"GPU {i}        : {gpu_name} ({gpu_mem:.2f} GB VRAM)")
    else:
        print(f"Status       : CPU ONLY (Pelatihan akan sangat lambat)")
    print("-" * 60)
    print(f"Library      : PyTorch {torch.__version__}")
    print("=" * 60)
    print("\n")

def load_image_tensor(path_or_url, device, size=(480, 640)):
    try:
        if path_or_url.startswith('http'):
            response = requests.get(path_or_url)
            img = Image.open(BytesIO(response.content)).convert('RGB')
        else:
            img = Image.open(path_or_url).convert('RGB')
            
        transform = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor()
        ])
        return transform(img).unsqueeze(0).to(device)
    except Exception as e:
        print(f"Error loading image: {e}")
        return torch.rand(1, 3, size[0], size[1]).to(device)

def save_snapshot(step, pattern, composed_img, heatmap, save_dir):
    vutils.save_image(pattern, f"{save_dir}/pattern_step_{step:04d}.png", normalize=False)
    heatmap_np = heatmap.detach().cpu().numpy()[0, 0]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    composed_np = composed_img.detach().cpu().numpy()[0].transpose(1, 2, 0)
    axes[0].imshow(np.clip(composed_np, 0, 1))
    axes[0].set_title(f"Step {step}: Composed Image")
    axes[0].axis('off')
    
    im = axes[1].imshow(heatmap_np, cmap='jet', vmin=0, vmax=1)
    axes[1].set_title(f"Step {step}: Saliency Map")
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1])
    plt.savefig(f"{save_dir}/analysis_step_{step:04d}.png")
    plt.close()

def save_progress_plot(history, filename="optimization_progress.png"):
    steps = range(len(history['total']))
    plt.figure(figsize=(10, 5))
    plt.plot(steps, history['total'], label='Total Loss', color='black', linewidth=2)
    plt.plot(steps, history['saliency'], label='Saliency Loss (Scaled)', color='red', linestyle='--')
    plt.plot(steps, history['style'], label='Style Loss (Scaled)', color='blue', linestyle='--')
    plt.xlabel('Optimization Steps')
    plt.ylabel('Loss Value')
    plt.title('Camouflage Optimization Trajectory')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(filename)
    plt.close()

# ==============================================================================
# 5. MAIN OPTIMIZATION LOOP
# ==============================================================================
def run_optimization():
    print_device_info()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = "optimization_logs"
    os.makedirs(output_dir, exist_ok=True)
    
    # ---------------------------------------------------------
    # CONFIGURATION
    # ---------------------------------------------------------
    BG_IMAGE_SOURCE = "AUSCAM.png" 
    
    TARGET_WIDTH = 77
    TARGET_HEIGHT = 180
    TARGET_X = 43
    TARGET_Y = 200
    
    if TARGET_X + TARGET_WIDTH > 640: TARGET_WIDTH = 640 - TARGET_X
    if TARGET_Y + TARGET_HEIGHT > 480: TARGET_HEIGHT = 480 - TARGET_Y
    # ---------------------------------------------------------

    # --- Setup Models ---
    print("--- Initializing Models ---")
    netG = Generator().to(device)
    if torch.cuda.is_available():
        try:
            state = torch.load('generator_kamuflase.pth', map_location=device)
            netG.load_state_dict(state, strict=False)
            print("[v] Generator weights loaded.")
        except FileNotFoundError:
            print("[!] Warning: 'generator_kamuflase.pth' not found. Using random init.")
    
    # KUNCI: Kita harus mengaktifkan training pada BatchNorm Generator
    # agar statistik bisa beradaptasi dengan background baru (One-Shot Learning)
    netG.train() # Ubah dari eval() ke train() untuk kasus ini, atau tetap eval() tapi Z harus bergerak kuat.
    
    sal_loss_fn = SaliconLoss("salicon_checkpoint.pth", device)
    style_loss_fn = GramMatrixLoss(device)
    
    # --- Setup Inputs ---
    print(f"--- Loading Background: {BG_IMAGE_SOURCE} ---")
    background = load_image_tensor(BG_IMAGE_SOURCE, device, size=(480, 640))
    
    # Optimization Target: Latent Vector Z
    # Kita mulai dengan variansi tinggi
    z = (torch.randn(1, 100, 1, 1, device=device) * 1.5).requires_grad_(True)
    
    # Optimizer: Gunakan LR cukup agresif di awal
    optimizer = optim.Adam([z], lr=0.05)
    
    history = {'total': [], 'saliency': [], 'style': []}
    
    print("\n--- Starting Optimization Loop (FIXED NORMALIZATION) ---")
    print(f"Target Area: X={TARGET_X}, Y={TARGET_Y}, Dim={TARGET_WIDTH}x{TARGET_HEIGHT} (WxH)")
    print(f"{'Step':<6} | {'Total Loss':<12} | {'Sal Loss':<10} | {'Style Loss':<12} | {'Px Range':<20}")
    print("-" * 75)
    
    start_time = time.time()
    TOTAL_STEPS = 200 
    
    for step in range(TOTAL_STEPS + 1):
        optimizer.zero_grad()
        
        # 1. Generate Pattern
        pattern_raw = netG(z) 
        pattern = (pattern_raw + 1) / 2.0 
        
        # 2. Resize
        pattern_resized = F.interpolate(pattern, size=(TARGET_HEIGHT, TARGET_WIDTH), mode='bilinear')
        
        # 3. Superimpose
        composed_img = background.clone()
        composed_img[:, :, TARGET_Y:TARGET_Y+TARGET_HEIGHT, TARGET_X:TARGET_X+TARGET_WIDTH] = pattern_resized
        
        mask = torch.zeros(1, 1, 480, 640).to(device)
        mask[:, :, TARGET_Y:TARGET_Y+TARGET_HEIGHT, TARGET_X:TARGET_X+TARGET_WIDTH] = 1.0
        
        # 4. Calculate Losses
        saliency_score, heatmap = sal_loss_fn(composed_img, mask)
        
        bg_crop = background[:, :, TARGET_Y:TARGET_Y+TARGET_HEIGHT, TARGET_X:TARGET_X+TARGET_WIDTH]
        style_score = style_loss_fn(pattern_resized, bg_crop)
        
        # Weights (Adjusted)
        # Gram Matrix Loss value is typically very small (e.g. 1e-8), so we need HUGE weight
        # Salieny is around 0.1 - 0.5.
        w_sal = 50.0 
        w_style = 10000000.0 # 1e7: Boost style gradient massively
        
        total_loss = (w_sal * saliency_score) + (w_style * style_score)
        
        # 5. Backprop
        total_loss.backward()
        optimizer.step()
        
        # 6. Logging
        history['total'].append(total_loss.item())
        history['saliency'].append(saliency_score.item() * w_sal) 
        history['style'].append(style_score.item() * w_style)     
        
        if step % 10 == 0: 
            p_min = pattern.min().item()
            p_max = pattern.max().item()
            # Gunakan Scientific Notation (.4e) untuk melihat nilai style yang sangat kecil
            print(f"{step:<6} | {total_loss.item():.4f}       | {saliency_score.item():.4f}     | {style_score.item():.4e}   | [{p_min:.2f}, {p_max:.2f}]")
            
            if step % 50 == 0 or step == TOTAL_STEPS:
                save_snapshot(step, pattern, composed_img, heatmap, output_dir)
                save_progress_plot(history, filename=f"{output_dir}/progress_curve.png")

    duration = time.time() - start_time
    print(f"\nOptimization Complete in {duration:.2f} seconds.")
    print(f"Results saved in folder: '{output_dir}/'")

if __name__ == "__main__":
    run_optimization()