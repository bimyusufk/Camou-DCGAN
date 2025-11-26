import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
import torchvision.transforms as transforms
import torchvision.datasets as dset
import numpy as np
import matplotlib.pyplot as plt
import time  # Ditambahkan untuk monitoring waktu

# ==============================================================================
# 1. KONFIGURASI HYPERPARAMETER
# ==============================================================================
# Konfigurasi ini disesuaikan untuk kestabilan pelatihan pada dataset tekstur.
# Ukuran citra 64x64 adalah standar DCGAN untuk menghindari masalah gradien.
config = {
    'image_size': 64,       # Ukuran spasial citra training (semua akan di-resize ke ini)
    'nc': 3,                # Jumlah channel warna (RGB = 3)
    'nz': 100,              # Ukuran vektor latent (z)
    'ngf': 64,              # Ukuran feature map pada Generator
    'ndf': 64,              # Ukuran feature map pada Discriminator
    'num_epochs': 50,       # Jumlah epoch pelatihan
    'lr': 0.0002,           # Learning rate (rekomendasi paper Radford et al.)
    'beta1': 0.5,           # Beta1 untuk optimizer Adam (0.5 terbukti lebih stabil dari 0.9)
    'batch_size': 128,      # Ukuran batch
    'workers': 2,           # Jumlah worker untuk dataloader
    'device': torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
}

# ==============================================================================
# 2. INISIALISASI BOBOT (WEIGHT INITIALIZATION)
# ==============================================================================
# CRITICAL: DCGAN sangat sensitif terhadap inisialisasi bobot.
# Paper menyarankan distribusi Normal (mean=0, std=0.02).
# Jangan menggunakan inisialisasi default PyTorch (Xavier/Kaiming) untuk DCGAN murni.
def weights_init(m):
    classname = m.__class__.__name__
    if 'Conv' in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif 'BatchNorm' in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

# ==============================================================================
# 3. ARSITEKTUR GENERATOR (G)
# ==============================================================================
# Generator bertujuan memetakan vektor latent (z) ke ruang data (citra).
# Menggunakan Transposed Convolution (Deconvolution) untuk upsampling.
class Generator(nn.Module):
    def __init__(self, nz, ngf, nc):
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            # Input adalah vektor Z (nz) -> diproyeksikan ke spasial
            # State: (nz) x 1 x 1
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            # State: (ngf*8) x 4 x 4

            # Upsampling 1
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # State: (ngf*4) x 8 x 8

            # Upsampling 2
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # State: (ngf*2) x 16 x 16

            # Upsampling 3
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # State: (ngf) x 32 x 32

            # Output Layer
            # Menggunakan Tanh agar output berada di rentang [-1, 1]
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
            # Final State: (nc) x 64 x 64
        )

    def forward(self, input):
        return self.main(input)

# ==============================================================================
# 4. ARSITEKTUR DISCRIMINATOR (D)
# ==============================================================================
# Classifier biner: Real vs Fake.
# Menggunakan Strided Convolution (stride=2) untuk downsampling, BUKAN Max Pooling.
# Ini membiarkan jaringan belajar fungsi downsampling sendiri.
class Discriminator(nn.Module):
    def __init__(self, nc, ndf):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            # Input: (nc) x 64 x 64
            # Layer 1: Tidak menggunakan Batch Norm di layer pertama (sesuai paper)
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True), # LeakyReLU mencegah 'dying gradient'
            # State: (ndf) x 32 x 32

            # Layer 2
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # State: (ndf*2) x 16 x 16

            # Layer 3
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # State: (ndf*4) x 8 x 8

            # Layer 4
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # State: (ndf*8) x 4 x 4

            # Output Layer: Collapse ke 1 value (Real/Fake probability)
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, input):
        return self.main(input)

# ==============================================================================
# 5. FUNGSI UTILITAS UNTUK PELATIHAN
# ==============================================================================

def print_device_info():
    """Mencetak informasi detail mengenai hardware yang digunakan."""
    print("=" * 60)
    print("SISTEM MONITORING HARDWARE")
    print("=" * 60)
    
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"Status       : GPU (CUDA) AKTIF")
        print(f"Jumlah GPU   : {device_count}")
        for i in range(device_count):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_mem = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"GPU {i}        : {gpu_name} ({gpu_mem:.2f} GB VRAM)")
    else:
        print(f"Status       : CPU ONLY (Pelatihan akan sangat lambat)")
    
    print("-" * 60)
    print(f"Device Target: {config['device']}")
    print("=" * 60)
    print("\n")

def train_gan(dataloader):
    """
    Fungsi loop utama pelatihan.
    Argumen:
        dataloader: PyTorch DataLoader berisi dataset kamuflase.
    """
    # Cetak info hardware sebelum memuat model
    print_device_info()

    # Instansiasi Model
    netG = Generator(config['nz'], config['ngf'], config['nc']).to(config['device'])
    netD = Discriminator(config['nc'], config['ndf']).to(config['device'])

    # Terapkan inisialisasi bobot khusus
    netG.apply(weights_init)
    netD.apply(weights_init)

    # Loss Function & Optimizers
    criterion = nn.BCELoss() # Binary Cross Entropy

    # Label konvensi: 1 untuk Real, 0 untuk Fake
    real_label = 1.
    fake_label = 0.

    optimizerD = optim.Adam(netD.parameters(), lr=config['lr'], betas=(config['beta1'], 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=config['lr'], betas=(config['beta1'], 0.999))

    print(f"Memulai Pelatihan untuk {config['num_epochs']} Epochs...")
    G_losses = []
    D_losses = []

    # Fixed noise untuk visualisasi progress (agar input konsisten saat pengecekan)
    fixed_noise = torch.randn(64, config['nz'], 1, 1, device=config['device'])
    
    global_start_time = time.time()

    for epoch in range(config['num_epochs']):
        epoch_start_time = time.time()
        
        for i, data in enumerate(dataloader, 0):
            ############################
            # (1) Update D network: maximize log(D(x)) + log(1 - D(G(z)))
            ############################
            netD.zero_grad()
            
            # -- Latih dengan batch Asli (Real) --
            real_cpu = data[0].to(config['device'])
            b_size = real_cpu.size(0)
            label = torch.full((b_size,), real_label, dtype=torch.float, device=config['device'])
            
            output = netD(real_cpu).view(-1)
            errD_real = criterion(output, label)
            errD_real.backward()
            D_x = output.mean().item()

            # -- Latih dengan batch Palsu (Fake) --
            noise = torch.randn(b_size, config['nz'], 1, 1, device=config['device'])
            fake = netG(noise)
            label.fill_(fake_label)
            
            output = netD(fake.detach()).view(-1) # Detach agar gradien tidak mengalir ke G saat update D
            errD_fake = criterion(output, label)
            errD_fake.backward()
            D_G_z1 = output.mean().item()
            
            errD = errD_real + errD_fake
            optimizerD.step()

            ############################
            # (2) Update G network: maximize log(D(G(z)))
            ############################
            netG.zero_grad()
            label.fill_(real_label)  # Label 'fake' dianggap 'real' untuk loss G (menipu D)
            
            output = netD(fake).view(-1)
            errG = criterion(output, label)
            errG.backward()
            D_G_z2 = output.mean().item()
            
            optimizerG.step()

            # Output training stats (Log yang lebih rapi)
            if i % 50 == 0:
                elapsed_time = time.time() - global_start_time
                print(f"[Epoch {epoch:02d}/{config['num_epochs']}] [Batch {i:03d}/{len(dataloader)}] "
                      f"| Loss_D: {errD.item():.4f} | Loss_G: {errG.item():.4f} "
                      f"| D(x): {D_x:.4f} | D(G(z)): {D_G_z1:.4f} / {D_G_z2:.4f} "
                      f"| Time: {elapsed_time:.1f}s")

            # Simpan loss untuk plotting nanti
            G_losses.append(errG.item())
            D_losses.append(errD.item())
        
        # Ringkasan per Epoch
        epoch_duration = time.time() - epoch_start_time
        print(f">>> Selesai Epoch {epoch} dalam {epoch_duration:.2f} detik.")

    print("Pelatihan Selesai.")
    return netG, G_losses, D_losses

# ==============================================================================
# 6. CONTOH PENGGUNAAN (DATASET LOADER)
# ==============================================================================
if __name__ == '__main__':
    # Pastikan Anda memiliki folder dataset dengan struktur:
    # dataset/
    #   ├── class_folder/
    #       ├── image1.jpg
    #       ├── image2.jpg
    
    # Ganti path ini dengan path dataset kamuflase Anda
    dataroot = "./datasets" 

    try:
        # Transformasi: Resize ke 64x64, CenterCrop, konversi ke Tensor, Normalisasi
        dataset = dset.ImageFolder(root=dataroot,
                                   transform=transforms.Compose([
                                       transforms.Resize(config['image_size']),
                                       transforms.CenterCrop(config['image_size']),
                                       transforms.ToTensor(),
                                       transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                                   ]))

        dataloader = torch.utils.data.DataLoader(dataset, batch_size=config['batch_size'],
                                                 shuffle=True, num_workers=config['workers'])

        # Jalankan pelatihan
        netG, G_loss, D_loss = train_gan(dataloader)

        # Simpan model
        torch.save(netG.state_dict(), 'generator_kamuflase.pth')
        print("Model Generator berhasil disimpan.")

    except Exception as e:
        print(f"Error: {e}")
        print("Pastikan path 'dataroot' menunjuk ke folder yang berisi subfolder gambar.")