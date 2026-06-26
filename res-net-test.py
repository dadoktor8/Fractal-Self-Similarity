import torch
import torch.nn as nn
from torchvision import models
from torch.utils.data import DataLoader
import time
from main import (
    get_file_lists_and_split, 
    load_images_from_file_list,
    CustomAIDetectionDataset
)
TRAIN_PATH = r"D:\Projects\Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum\FractalCNN-ImageDetection\archive\Dataset\Train"
TEST_PATH = r"D:\Projects\Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum\FractalCNN-ImageDetection\archive\Dataset\Test"
VALIDATION_PATH = r"D:\Projects\Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum\FractalCNN-ImageDetection\archive\Dataset\Validation"
class ResNet50Baseline(nn.Module):
    """
    Standard ResNet-50 baseline for comparison.
    This is what most people would try first.
    """
    def __init__(self, num_classes=2, pretrained=True):
        super(ResNet50Baseline, self).__init__()
        
        # Load pretrained ResNet-50
        self.resnet = models.resnet50(pretrained=pretrained)
        
        # Replace final layer for binary classification
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, num_classes)
    
    def forward(self, x):
        return self.resnet(x)


def train_resnet_baseline(train_loader, val_loader, test_loader, num_epochs=25):
    """
    Train ResNet-50 baseline for comparison with FractalCNN
    """
    print("="*80)
    print("📊 BASELINE: Training ResNet-50")
    print("="*80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create model
    model = ResNet50Baseline(num_classes=2, pretrained=True).to(device)
    
    print(f"   Device: {device}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"   Architecture: ResNet-50 (pretrained on ImageNet)")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    
    best_val_acc = 0.0
    patience = 5
    patience_counter = 0
    
    print(f"\n🎯 Training for up to {num_epochs} epochs...")
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            if (batch_idx + 1) % 100 == 0:
                print(f"   Epoch {epoch+1}/{num_epochs} - Batch {batch_idx+1}/{len(train_loader)} - "
                      f"Loss: {loss.item():.4f}")
        
        train_acc = train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}/{num_epochs} - "
              f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f} - "
              f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), 'resnet50_baseline_best.pth')
            print(f"   ✓ New best model saved!")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n⏸️  Early stopping at epoch {epoch+1}")
                break
    
    training_time = time.time() - start_time
    
    # Load best model for testing
    model.load_state_dict(torch.load('resnet50_baseline_best.pth'))
    
    # Test
    print(f"\n🧪 Testing ResNet-50 baseline...")
    model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()
    
    test_acc = test_correct / test_total
    
    # Results
    print(f"\n{'='*80}")
    print("📊 RESNET-50 BASELINE RESULTS")
    print(f"{'='*80}")
    print(f"   Best Val Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"   Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"   Training Time: {training_time/3600:.2f} hours")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*80}")
    
    return {
        'name': 'ResNet-50 Baseline',
        'val_acc': best_val_acc,
        'test_acc': test_acc,
        'training_time_hours': training_time / 3600,
        'parameters': sum(p.numel() for p in model.parameters())
    }


# Usage
if __name__ == "__main__":
    print(" Training ResNet-50 Baseline for Comparison")
    print("This will take ~2-3 hours")
    print("="*80)
    
    # Step 1: Get file splits (same as FractalCNN)
    print("\n Loading dataset (using same 80k split as FractalCNN)...")
    file_splits = get_file_lists_and_split(TRAIN_PATH, max_total_images=80000)
    
    # Step 2: Load images
    print("\n Loading training data...")
    real_train = load_images_from_file_list(file_splits['train']['real'], 'real_train')
    fake_train = load_images_from_file_list(file_splits['train']['fake'], 'fake_train')
    
    print("\n Loading validation data...")
    real_val = load_images_from_file_list(file_splits['val']['real'], 'real_val')
    fake_val = load_images_from_file_list(file_splits['val']['fake'], 'fake_val')
    
    print("\n Loading test data...")
    real_test = load_images_from_file_list(file_splits['test']['real'], 'real_test')
    fake_test = load_images_from_file_list(file_splits['test']['fake'], 'fake_test')
    
    # Step 3: Create datasets
    print("\n Creating PyTorch datasets...")
    train_dataset = CustomAIDetectionDataset(real_train, fake_train)
    val_dataset = CustomAIDetectionDataset(real_val, fake_val)
    test_dataset = CustomAIDetectionDataset(real_test, fake_test)
    
    # Step 4: Create data loaders
    batch_size = 16 if torch.cuda.is_available() else 8
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                           num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                            num_workers=0, pin_memory=True)
    
    print(f" Data loaded: {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test")
    
    # Step 5: Train ResNet
    result = train_resnet_baseline(train_loader, val_loader, test_loader, num_epochs=25)
    
    print("\n ResNet-50 baseline training complete!")