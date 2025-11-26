import torch
import torch.nn as nn
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import numpy as np

# ==============================================================================
# 1. DEFINISI ARSITEKTUR (HARUS IDENTIK DENGAN PELATIHAN)
# ==============================================================================
# Kita perlu mendefinisikan ulang class Generator agar PyTorch tahu
# di mana harus menempatkan bobot yang kita load.
class Generator(nn.Module):
    def __init__(self, nz=100, ngf=64, nc=3):
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            # Input adalah vektor Z (nz) -> diproyeksikan ke spasial
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            
            # Upsampling 1
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            
            # Upsampling 2
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            
            # Upsampling 3
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            
            # Output Layer
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, input):
        return self.main(input)

# ==============================================================================
# 2. FUNGSI LOAD & GENERATE
# ==============================================================================

def load_model(model_path, device):
    """
    Memuat model Generator dan menangani perpindahan GPU->CPU jika perlu.
    """
    # Inisialisasi arsitektur kosong
    netG = Generator(nz=100, ngf=64, nc=3).to(device)
    
    # Load bobot (state_dict)
    # map_location='cpu' penting jika Anda training di GPU tapi inference di laptop biasa
    if device.type == 'cpu':
        state_dict = torch.load(model_path, map_location=torch.device('cpu'))
    else:
        state_dict = torch.load(model_path)
        
    netG.load_state_dict(state_dict)
    
    # Set ke mode evaluasi (penting untuk mematikan perilaku BatchNorm saat training)
    netG.eval() 
    print(f"Model berhasil dimuat dari: {model_path}")
    print(f"Berjalan di device: {device}")
    return netG

def generate_pattern(netG, num_patterns=1, device=None):
    """
    Menghasilkan pola kamuflase baru dari noise acak.
    """
    with torch.no_grad(): # Matikan perhitungan gradien untuk menghemat memori
        # 1. Buat Latent Vector (Noise)
        # Bentuk: (Batch Size, Latent Size, 1, 1)
        noise = torch.randn(num_patterns, 100, 1, 1, device=device)
        
        # 2. Forward Pass (Generate)
        fake_image = netG(noise)
        
        # 3. Normalisasi Output untuk Visualisasi
        # Output Tanh ada di [-1, 1], kita ubah ke [0, 1] untuk ditampilkan
        fake_image = (fake_image + 1) / 2.0
        
    return fake_image

# ==============================================================================
# 3. EKSEKUSI UTAMA
# ==============================================================================
if __name__ == "__main__":
    # Konfigurasi Path
    MODEL_PATH = "generator_kamuflase.pth" # Pastikan file ini ada di folder sama
    OUTPUT_FILENAME = "pola_kamuflase_generated.png"
    
    # Deteksi Device Otomatis
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    try:
        # 1. Load Model
        netG = load_model(MODEL_PATH, device)
        
        # 2. Generate Gambar (Misal buat grid 4x4 = 16 gambar)
        print("Sedang menghasilkan pola...")
        patterns = generate_pattern(netG, num_patterns=16, device=device)
        
        # 3. Visualisasi dan Simpan
        plt.figure(figsize=(8, 8))
        plt.axis("off")
        plt.title("Generated Camouflage Patterns")
        
        # Buat grid gambar
        grid_img = vutils.make_grid(patterns.cpu(), padding=2, normalize=False)
        plt.imshow(np.transpose(grid_img.numpy(), (1, 2, 0)))
        
        # Simpan ke file
        plt.savefig(OUTPUT_FILENAME, bbox_inches='tight', pad_inches=0.1)
        print(f"Gambar berhasil disimpan ke: {OUTPUT_FILENAME}")
        plt.show()

    except FileNotFoundError:
        print(f"ERROR: File '{MODEL_PATH}' tidak ditemukan.")
        print("Pastikan Anda sudah menjalankan pelatihan (dcgan_camouflage.py) terlebih dahulu.")
    except Exception as e:
        print(f"Terjadi kesalahan: {e}")