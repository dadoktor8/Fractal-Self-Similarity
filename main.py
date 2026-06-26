import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import cv2
from torchvision import transforms
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
import os
import glob
import random
import argparse
from PIL import Image
import time

from AIDetectionDataset import CustomAIDetectionDataset
import FractalTrainer
from Fractal_CNN import FractalCNN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_latest_checkpoint(run_name):
    """Return (checkpoint_path, start_epoch, best_acc) or (None, 0, 0.0)."""
    # Primary: every-epoch rolling file saved by FractalTrainer
    latest_path = f'latest_{run_name}.pth'
    if os.path.exists(latest_path):
        data = torch.load(latest_path, map_location='cpu')
        if isinstance(data, dict) and 'state_dict' in data:
            epoch    = data['epoch']
            best_acc = data['best_val_acc']
            print(f"Found latest checkpoint: {latest_path}  (epoch {epoch}, best {best_acc*100:.2f}%)")
            return latest_path, epoch, best_acc

    # Fallback: periodic milestone checkpoints (every 5 epochs)
    import re
    candidates = glob.glob(f'checkpoint_{run_name}_epoch*.pth')
    if not candidates:
        return None, 0, 0.0

    best_ckpt, best_epoch = None, 0
    for path in candidates:
        m = re.search(r'epoch(\d+)_', path)
        if m and int(m.group(1)) > best_epoch:
            best_epoch = int(m.group(1))
            best_ckpt  = path

    # Get best_acc from the CSV log
    import csv as _csv
    best_acc = 0.0
    log_file = f'training_log_{run_name}.csv'
    if os.path.exists(log_file):
        with open(log_file, newline='') as f:
            for row in _csv.DictReader(f):
                v = float(row.get('best_val_accuracy', 0))
                if v > best_acc:
                    best_acc = v

    return best_ckpt, best_epoch, best_acc

# Dataset paths
TRAIN_PATH = r"D:\Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum\Dataset\Train"
TEST_PATH = r"D:\Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum\Dataset\Test"
VALIDATION_PATH = r"D:\Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum\Dataset\Validation"

# Dataset class (fixed naming)
'''def load_dataset_from_path(dataset_path, max_images_per_class=None):
    """Load dataset from a specific path"""
    print(f"📂 Loading from: {dataset_path}")
    
    real_path = os.path.join(dataset_path, "Real")
    fake_path = os.path.join(dataset_path, "Fake") 
    
    if not os.path.exists(real_path) or not os.path.exists(fake_path):
        print(f"❌ Real or Fake folder not found in {dataset_path}")
        return None, None
        
    real_images = []
    fake_images = []
    
    # Load real images
    real_files = glob.glob(os.path.join(real_path, "*"))
    if max_images_per_class:
        real_files = real_files[:max_images_per_class]
    
    print(f"   Loading {len(real_files)} real images...")
    for i, img_path in enumerate(real_files):
        try:
            img = Image.open(img_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            if max(img.size) > 512:
                img = img.resize((256, 256), Image.Resampling.LANCZOS)
            
            img_array = np.array(img)
            real_images.append(img_array)
            
            if (i + 1) % 1000 == 0:
                print(f"      Real: {i+1}/{len(real_files)}")
                
        except Exception as e:
            continue
    
    # Load fake images
    fake_files = glob.glob(os.path.join(fake_path, "*"))
    if max_images_per_class:
        fake_files = fake_files[:max_images_per_class]
    
    print(f"   Loading {len(fake_files)} fake images...")
    for i, img_path in enumerate(fake_files):
        try:
            img = Image.open(img_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')
                
            if max(img.size) > 512:
                img = img.resize((256, 256), Image.Resampling.LANCZOS)
            
            img_array = np.array(img)
            fake_images.append(img_array)
            
            if (i + 1) % 1000 == 0:
                print(f"      Fake: {i+1}/{len(fake_files)}")
                
        except Exception as e:
            continue
    
    print(f"   ✅ Loaded {len(real_images)} real, {len(fake_images)} fake")
    return real_images, fake_images

def load_dataset_from_path(dataset_path, max_images_per_class=None):
    """Load dataset from a specific path"""
    print(f"📂 Loading from: {dataset_path}")
    
    real_path = os.path.join(dataset_path, "Real")
    fake_path = os.path.join(dataset_path, "Fake") 
    
    if not os.path.exists(real_path) or not os.path.exists(fake_path):
        print(f"❌ Real or Fake folder not found in {dataset_path}")
        return None, None
        
    real_images = []
    fake_images = []
    
    # Load real images
    real_files = glob.glob(os.path.join(real_path, "*"))
    if max_images_per_class:
        real_files = real_files[:max_images_per_class]
    
    print(f"   Loading {len(real_files)} real images...")
    for i, img_path in enumerate(real_files):
        try:
            img = Image.open(img_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            if max(img.size) > 512:
                img = img.resize((256, 256), Image.Resampling.LANCZOS)
            
            img_array = np.array(img)
            real_images.append(img_array)
            
            if (i + 1) % 1000 == 0:
                print(f"      Real: {i+1}/{len(real_files)}")
                
        except Exception as e:
            continue
    
    # Load fake images
    fake_files = glob.glob(os.path.join(fake_path, "*"))
    if max_images_per_class:
        fake_files = fake_files[:max_images_per_class]
    
    print(f"   Loading {len(fake_files)} fake images...")
    for i, img_path in enumerate(fake_files):
        try:
            img = Image.open(img_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')
                
            if max(img.size) > 512:
                img = img.resize((256, 256), Image.Resampling.LANCZOS)
            
            img_array = np.array(img)
            fake_images.append(img_array)
            
            if (i + 1) % 1000 == 0:
                print(f"      Fake: {i+1}/{len(fake_files)}")
                
        except Exception as e:
            continue
    
    print(f"   ✅ Loaded {len(real_images)} real, {len(fake_images)} fake")
    return real_images, fake_images
'''
def check_all_datasets():
    """Check all three dataset folders"""
    print("📋 Checking All Dataset Folders")
    print("=" * 40)
    
    datasets = {
        "Train": TRAIN_PATH,
        "Test": TEST_PATH, 
        "Validation": VALIDATION_PATH
    }
    
    all_good = True
    for name, path in datasets.items():
        print(f"\n📂 {name}: {path}")
        
        if not os.path.exists(path):
            print(f"   ❌ Path doesn't exist!")
            all_good = False
            continue
            
        real_path = os.path.join(path, "Real")
        fake_path = os.path.join(path, "Fake")
        
        if os.path.exists(real_path) and os.path.exists(fake_path):
            real_count = len(glob.glob(os.path.join(real_path, "*")))
            fake_count = len(glob.glob(os.path.join(fake_path, "*")))
            print(f"   ✅ Real: {real_count}, Fake: {fake_count}")
        else:
            print(f"   ❌ Missing Real/Fake folders")
            all_good = False
    
    return all_good

def check_train_dataset():
    """Check just the train dataset"""
    print("📋 Checking Train Dataset")
    print("=" * 30)
    
    print(f"📂 Train: {TRAIN_PATH}")
    
    if not os.path.exists(TRAIN_PATH):
        print(f"   ❌ Path doesn't exist!")
        return False
        
    real_path = os.path.join(TRAIN_PATH, "Real")
    fake_path = os.path.join(TRAIN_PATH, "Fake")
    
    if os.path.exists(real_path) and os.path.exists(fake_path):
        real_count = len(glob.glob(os.path.join(real_path, "*")))
        fake_count = len(glob.glob(os.path.join(fake_path, "*")))
        print(f"   ✅ Real: {real_count}, Fake: {fake_count}")
        print(f"   📊 Total available: {real_count + fake_count}")
        return True
    else:
        print(f"   ❌ Missing Real/Fake folders")
        return False

def get_file_lists_and_split(dataset_path, max_total_images=300000):
    """Get file paths and split them BEFORE loading images"""
    print(f"📂 Analyzing dataset structure: {dataset_path}")
    print(f"🎯 Limiting to {max_total_images} total images")
    
    real_path = os.path.join(dataset_path, "Real")
    fake_path = os.path.join(dataset_path, "Fake")
    
    # Get all file paths (not loading images yet!)
    real_files = glob.glob(os.path.join(real_path, "*"))
    fake_files = glob.glob(os.path.join(fake_path, "*"))
    
    print(f"   Found {len(real_files)} real files")
    print(f"   Found {len(fake_files)} fake files")
    
    # Calculate how many per class for the limit
    max_per_class = max_total_images // 2  # 1500 per class for 3000 total
    
    # Balance the dataset and apply limit
    min_samples = min(len(real_files), len(fake_files), max_per_class)
    real_files = real_files[:min_samples]
    fake_files = fake_files[:min_samples]
    
    total_limited = min_samples * 2
    print(f"   Limited to {min_samples} per class ({total_limited} total)")
    print(f"   📊 Using {total_limited}/{len(glob.glob(os.path.join(real_path, '*'))) + len(glob.glob(os.path.join(fake_path, '*')))} available images")
    
    # Split file paths (70/15/15)
    from sklearn.model_selection import train_test_split
    
    real_train_files, real_temp_files = train_test_split(real_files, test_size=0.3, random_state=42)
    fake_train_files, fake_temp_files = train_test_split(fake_files, test_size=0.3, random_state=42)
    
    real_val_files, real_test_files = train_test_split(real_temp_files, test_size=0.5, random_state=42)
    fake_val_files, fake_test_files = train_test_split(fake_temp_files, test_size=0.5, random_state=42)
    
    splits = {
        'train': {'real': real_train_files, 'fake': fake_train_files},
        'val': {'real': real_val_files, 'fake': fake_val_files},
        'test': {'real': real_test_files, 'fake': fake_test_files}
    }
    
    print(f"\n📈 File splits (from {total_limited} images):")
    for split_name, split_data in splits.items():
        real_count = len(split_data['real'])
        fake_count = len(split_data['fake'])
        print(f"   {split_name.upper()}: {real_count} real + {fake_count} fake = {real_count + fake_count}")
    
    return splits

'''def load_images_from_file_list(file_list, split_name):
    """Load images from a list of file paths (memory efficient)"""
    print(f"🔄 Loading {split_name} images: {len(file_list)} files...")
    
    images = []
    failed_count = 0
    
    for i, img_path in enumerate(file_list):
        try:
            img = Image.open(img_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize for memory efficiency
            
            img = img.resize((256, 256), Image.Resampling.LANCZOS)
            
            img_array = np.array(img)
            images.append(img_array)
            
            # Progress every 1000 images
            if (i + 1) % 1000 == 0:
                print(f"      {split_name}: {i+1}/{len(file_list)} ({((i+1)/len(file_list)*100):.1f}%)")
                
        except Exception as e:
            failed_count += 1
            continue
    
    if failed_count > 0:
        print(f"      ⚠️ Skipped {failed_count} corrupted files")
    
    print(f"   ✅ Loaded {len(images)} {split_name} images")
    return images
    '''
def train_fractal_cnn(seed=42):
    """Main training function - Optimized for 24GB RAM using Lazy Loading"""
    set_seed(seed)
    print("🚀 FRACTAL-CNN TRAINING (Memory Optimized)")
    print(f"   Seed: {seed}")
    print("=" * 50)
    
    # --- Step 1: Analyze and split file paths (This is fast and RAM-safe) ---
    if not check_train_dataset():
        print("❌ Dataset check failed!")
        return
    
    file_splits = get_file_lists_and_split(TRAIN_PATH, max_total_images=300000)
    
    if not file_splits:
        print("❌ Failed to split files!")
        return
    
    print(f"\n❓ Proceed with {sum(len(v['real']) + len(v['fake']) for v in file_splits.values())} images? (y/n): ", end="")
    if input().strip().lower() != 'y':
        print("Training cancelled.")
        return

    # --- Step 2: Initialize Datasets using PATHS ---
    # We no longer call 'load_images_from_file_list' here.
    print("\n🔄 Initializing PyTorch datasets (Lazy Loading)...")
    
    train_dataset = CustomAIDetectionDataset(
        real_paths=file_splits['train']['real'], 
        fake_paths=file_splits['train']['fake']
    )
    val_dataset = CustomAIDetectionDataset(
        real_paths=file_splits['val']['real'], 
        fake_paths=file_splits['val']['fake']
    )
    test_dataset = CustomAIDetectionDataset(
        real_paths=file_splits['test']['real'], 
        fake_paths=file_splits['test']['fake']
    )
    
    # --- Step 3: Create Data Loaders ---
    # num_workers=0 avoids shared memory errors on Windows.
    # pin_memory=False since it only helps when num_workers > 0.
    batch_size = 8 if torch.cuda.is_available() else 4

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=False)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=False)

    # --- Step 4: Training Setup ---
    epochs = 50
    lr = 0.00005

    print(f"\nInitializing Model & Trainer...")
    model = FractalCNN(num_fractal_levels=3, hidden_channels=32, num_classes=2,
                       denoiser_type='dncnn', freeze_denoiser=False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # --- Auto-resume from latest checkpoint for this seed ---
    run_name = f'seed{seed}'
    resume_path, start_epoch, initial_best_acc = find_latest_checkpoint(run_name)

    if resume_path:
        data = torch.load(resume_path, map_location=device)
        # latest_*.pth saves {'state_dict':..., 'epoch':..., 'best_val_acc':...}
        # milestone checkpoints save a bare OrderedDict (also a dict, so check the key)
        state_dict = data['state_dict'] if 'state_dict' in data else data
        model.load_state_dict(state_dict)
        print(f"Resuming from {resume_path} — continuing from epoch {start_epoch + 1}, best so far: {initial_best_acc*100:.2f}%")
    else:
        print("No checkpoint found — starting fresh.")

    trainer = FractalTrainer.FractalTrainer(model, device=device, lr=lr)

    # --- Step 5: Start Training ---
    log_file = f'training_log_{run_name}.csv'
    start_time = time.time()
    try:
        best_accuracy = trainer.train(train_loader, val_loader,
                                      num_epochs=epochs - start_epoch,
                                      log_file=log_file,
                                      start_epoch=start_epoch,
                                      initial_best_acc=initial_best_acc,
                                      run_name=run_name)
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted!")
        best_accuracy = 0.0

    training_time = time.time() - start_time

    # Final Testing
    if best_accuracy > 0:
        test_loss, test_accuracy = trainer.validate(test_loader)
        print(f"\n🎉 COMPLETE! Test Accuracy: {test_accuracy*100:.2f}%")

        # best_model_{run_name}.pth is already saved by the trainer on every new best;
        # this final save is just a clearly-named copy for reference.
        model_name = f"fractal_cnn_{run_name}_final_{best_accuracy:.4f}.pth"
        torch.save(model.state_dict(), model_name)

    return model, trainer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='FractalCNN Training')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42). Use 0, 1, 2 for 3-seed re-runs.')
    args = parser.parse_args()

    print("🔥 FractalCNN Training Script")
    print(f"   Seed: {args.seed}")
    print()

    train_fractal_cnn(seed=args.seed)