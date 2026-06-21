"""
Lifted by Phase J of the refactor.
"""



# ============================================================================
# Functions lifted from canonical generate scripts (Phase J)
# Each is byte-for-byte from its source; hashes recorded for verification.
# ============================================================================

# Lifted from scripts/legacy/generate_food101.py (hash: e57d4c63, 5 lines)
def normalize_for_model(img):
    """Normalize RGB image for model input using ImageNet normalization."""
    img = torch.clamp(img, 0, 1)
    normalized = (img - IMAGENET_MEAN.to(img.device)) / IMAGENET_STD.to(img.device)
    return normalized


# Lifted from scripts/legacy/generate_food101.py (hash: 0c4fe3ed, 4 lines)
def denormalize_from_model(img):
    """Denormalize from model space back to [0,1] using ImageNet normalization."""
    denorm = img * IMAGENET_STD.to(img.device) + IMAGENET_MEAN.to(img.device)
    return torch.clamp(denorm, 0, 1)


# Lifted from scripts/legacy/generate_food101.py (hash: f5f28dd5, 30 lines)
def generate_fourier_noise(shape, beta_range=(1.0, 3.0), device=None):
    """Generate Fourier noise with 1/f^beta spectrum for RGB images (GPU-optimized)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    b, c, h, w = shape
    noise = torch.randn(shape, device=device)

    # Create frequency grid on GPU
    fy = torch.fft.fftfreq(h, device=device).view(-1, 1)
    fx = torch.fft.fftfreq(w, device=device).view(1, -1)
    freq = torch.sqrt(fx**2 + fy**2)

    # Apply power law scaling
    beta = torch.empty(1).uniform_(*beta_range).item()
    scale = 1.0 / (freq + 1e-6) ** beta
    scale = scale / scale.max()

    # Apply scaling in frequency domain
    noise_f = torch.fft.fftn(noise, dim=(-2, -1))
    noise_f = noise_f * scale
    noise = torch.fft.ifftn(noise_f, dim=(-2, -1)).real

    # Normalize each channel independently to [0, 1]
    for i in range(b):
        for j in range(c):
            channel = noise[i, j]
            noise[i, j] = (channel - channel.min()) / (channel.max() - channel.min() + 1e-8)

    return noise


# Lifted from scripts/legacy/generate_food101.py (hash: 6b6fb157, 24 lines)
def bilinear_sample(image, x_coords, y_coords):
    """Bilinear interpolation for smooth sampling"""
    h, w = image.shape
    device = image.device

    x0 = torch.floor(x_coords).long()
    x1 = x0 + 1
    y0 = torch.floor(y_coords).long()
    y1 = y0 + 1

    x0 = torch.clamp(x0, 0, w - 1)
    x1 = torch.clamp(x1, 0, w - 1)
    y0 = torch.clamp(y0, 0, h - 1)
    y1 = torch.clamp(y1, 0, h - 1)

    wx = x_coords - x0.float()
    wy = y_coords - y0.float()

    result = (image[y0, x0] * (1 - wx) * (1 - wy) +
              image[y0, x1] * wx * (1 - wy) +
              image[y1, x0] * (1 - wx) * wy +
              image[y1, x1] * wx * wy)

    return result

