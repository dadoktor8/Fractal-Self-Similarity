import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import urllib.request
import os

# ─────────────────────────────────────────────
# DnCNN — Learned Denoiser
# ─────────────────────────────────────────────

class DnCNN(nn.Module):
    def __init__(self, channels=1, num_layers=17):
        super(DnCNN, self).__init__()
        layers = [nn.Conv2d(channels, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(num_layers - 2):
            layers += [
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            ]
        layers.append(nn.Conv2d(64, channels, kernel_size=3, padding=1))
        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):
        noise = self.dncnn(x)   # predicts the noise
        return x - noise        # returns clean image

def load_pretrained_dncnn(model, weights_path='dncnn_weights.pth'):
    """
    Loads pretrained DnCNN weights.
    Downloads them automatically if not found locally.
    """
    url = "https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_gray_blind.pth"

    if not os.path.exists(weights_path):
        print(f"Downloading pretrained DnCNN weights...")
        urllib.request.urlretrieve(url, weights_path)
        print(f"Saved to {weights_path}")

    state_dict = torch.load(weights_path, map_location='cpu')

    # KAIR pretrained weights have a nested structure — flatten it
    new_state_dict = {}
    for k, v in state_dict.items():
        # strip any leading 'model.' prefix if present
        new_key = k.replace('model.', '')
        new_state_dict[new_key] = v

    try:
        model.dncnn.load_state_dict(new_state_dict, strict=True)
        print("Pretrained DnCNN weights loaded successfully.")
    except RuntimeError as e:
        print(f"Strict load failed: {e}")
        print("Trying non-strict load...")
        model.dncnn.load_state_dict(new_state_dict, strict=False)
        print("Non-strict load succeeded.")

    return model


# ─────────────────────────────────────────────
# FractalUnit
# ─────────────────────────────────────────────

class FractalUnit(nn.Module):
    
    def __init__(self, input_channel=32, hidden_channel=32):
        super(FractalUnit, self).__init__()
        
        self.branch_conv = nn.Conv2d(input_channel, hidden_channel, kernel_size=3, padding=1)
        self.fusion_conv = nn.Conv2d(input_channel, hidden_channel, kernel_size=3, padding=1)
        self.activation = nn.LeakyReLU(0.2)
        self.norm = nn.InstanceNorm2d(hidden_channel)
        
    def split_into_branches(self, x):
        b, c, h, w = x.shape
        mid_h, mid_w = h // 2, w // 2
        return [
            x[:, :, :mid_h, :mid_w],
            x[:, :, :mid_h, mid_w:],
            x[:, :, mid_h:, :mid_w],
            x[:, :, mid_h:, mid_w:]
        ]
    
    def forward(self, x): 
        branches = self.split_into_branches(x)
        
        processed_branches = []
        for branch in branches:
            processed = self.branch_conv(branch)
            processed = self.norm(processed)
            processed = self.activation(processed)
            processed_branches.append(processed)
            
        min_h = min(b.shape[2] for b in processed_branches)
        min_w = min(b.shape[3] for b in processed_branches)
        
        resized_branches = []
        for branch in processed_branches:
            if branch.shape[2] != min_h or branch.shape[3] != min_w:
                resized = F.interpolate(branch, size=(min_h, min_w), mode='bilinear', align_corners=False)
            else:
                resized = branch
            resized_branches.append(resized)
                
        fused = resized_branches[0]
        for branch in resized_branches[1:]:
            fused = fused * branch
        
        output = self.fusion_conv(fused)
        output = self.norm(output)
        output = self.activation(output)
        
        next_level_input = torch.mean(torch.stack(resized_branches), dim=0)
        
        return output, next_level_input


# ─────────────────────────────────────────────
# FractalCNN — Main Model
# ─────────────────────────────────────────────

class FractalCNN(nn.Module):

    def __init__(self, num_fractal_levels=3, hidden_channels=32, num_classes=2,
                 use_learned_denoiser=True, freeze_denoiser=True,
                 denoiser_type='median'):
        """
        denoiser_type:
            'median' — fixed median blur kernel=7 (original paper baseline)
            'dncnn'  — learned DnCNN denoiser (our novelty)
        """
        super(FractalCNN, self).__init__()

        self.num_fractal_levels = num_fractal_levels
        self.hidden_channels = hidden_channels
        self.denoiser_type = denoiser_type

        # ── Denoiser ──
        if denoiser_type == 'dncnn':
            # ── DnCNN learned denoiser (novelty) ──
            self.denoiser = DnCNN(channels=1, num_layers=17)
            if freeze_denoiser:
                for param in self.denoiser.parameters():
                    param.requires_grad = False
                print("DnCNN denoiser frozen — using pretrained weights as-is.")
            else:
                print("DnCNN denoiser unfrozen — will train jointly with FractalCNN.")
        elif denoiser_type == 'gaussian':
            # ── Gaussian blur (fixed, kernel=7, sigma=1.5, no learnable params) ──
            print("Using fixed Gaussian blur denoiser (kernel=7, sigma=1.5).")
        else:
            # ── Median blur (paper baseline, kernel=7, no learnable params) ──
            print("Using fixed median blur denoiser (kernel=7) — paper baseline.")

        # ── Spectral feature extraction ──
        self.spatial_conv1 = nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1)
        self.spatial_conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        
        # ── Fractal Units ──
        self.fractal_units = nn.ModuleList([
            FractalUnit(hidden_channels, hidden_channels)
            for _ in range(num_fractal_levels)
        ])
        
        # ── Classifier ──
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        classifier_input_size = hidden_channels * num_fractal_levels
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_size, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
        self.activation = nn.LeakyReLU(0.2)
        self.norm = nn.InstanceNorm2d(hidden_channels)

    def extract_noise_residual_median(self, x):
        """Paper baseline: fixed median blur (kernel=7), no learned params."""
        k = 7
        pad = k // 2
        x_padded = F.pad(x, [pad, pad, pad, pad], mode='reflect')
        patches = x_padded.unfold(2, k, 1).unfold(3, k, 1)
        blurred = patches.contiguous().view(*patches.shape[:4], -1).median(dim=-1).values
        return x - blurred

    def extract_noise_residual_gaussian(self, x):
        """Gaussian blur baseline: fixed kernel=7, sigma=1.5, no learned params."""
        blurred = TF.gaussian_blur(x, kernel_size=7, sigma=1.5)
        return x - blurred

    # ── DnCNN path (novelty) — kept for switching back ──
    def extract_noise_residual_torch(self, x):
        """Learned DnCNN denoiser — our novelty."""
        clean = self.denoiser(x)
        return x - clean
    
    def compute_fft_magnitude(self, x):
        fft = torch.fft.fft2(x)
        fft_shifted = torch.fft.fftshift(fft, dim=(-2, -1))
        magnitude = torch.abs(fft_shifted)
        # Normalise per sample without inplace slice assignment — inplace ops on
        # views break autograd version tracking when AMP is active.
        max_vals = magnitude.flatten(1).max(dim=1).values.clamp(min=1e-8)
        return magnitude / max_vals.view(-1, 1, 1, 1)
    
    def forward(self, x):
        batch_size = x.shape[0]

        if self.denoiser_type == 'dncnn':
            noise_residual = self.extract_noise_residual_torch(x)
        elif self.denoiser_type == 'gaussian':
            noise_residual = self.extract_noise_residual_gaussian(x)
        else:
            noise_residual = self.extract_noise_residual_median(x)
        spectrum = self.compute_fft_magnitude(noise_residual)
        
        features = self.spatial_conv1(spectrum)
        features = self.norm(features)
        features = self.activation(features)
        
        features = self.spatial_conv2(features)
        features = self.norm(features)
        features = self.activation(features)
        
        level_features = []
        current_spectrum = features 
        
        for level, fractal_unit in enumerate(self.fractal_units):
            if current_spectrum.shape[2] < 4 or current_spectrum.shape[3] < 4:
                print(f"Stopping at level {level}: spectrum too small {current_spectrum.shape}")
                break
            
            level_output, next_level_input = fractal_unit(current_spectrum)
            level_pooled = self.global_pool(level_output)
            level_features.append(level_pooled.view(batch_size, -1))
            current_spectrum = F.avg_pool2d(next_level_input, 2, stride=2)
            
        if level_features:
            combined_features = torch.cat(level_features, dim=1)
        else:
            combined_features = self.global_pool(features).view(batch_size, -1)
            expected_size = self.hidden_channels * self.num_fractal_levels
            if combined_features.shape[1] < expected_size:
                pad = expected_size - combined_features.shape[1]
                combined_features = F.pad(combined_features, (0, pad))
                
        return self.classifier(combined_features)


# ─────────────────────────────────────────────
# Usage
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Build model with frozen pretrained denoiser
    model = FractalCNN(
        num_fractal_levels=3,
        hidden_channels=32,
        use_learned_denoiser=True,
        freeze_denoiser=True       # set False to train jointly
    )

    # Load pretrained DnCNN weights (downloads automatically)
    model = load_pretrained_dncnn(model)

    # Quick sanity check
    dummy = torch.randn(2, 1, 224, 224)
    out = model(dummy)
    print(f"Output shape: {out.shape}")  # should be [2, 2]
    print("Pipeline working.")