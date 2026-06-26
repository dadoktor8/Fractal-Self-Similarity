import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import cv2
from torchvision import transforms
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_auc_score
import os
import gc
import csv
from PIL import Image

class FractalTrainer:
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu',
                 lr=0.001, denoiser_lr_factor=0.1):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        # Build parameter groups: denoiser gets a much smaller LR so pretrained
        # weights adapt gently; the rest train at the full rate.
        if hasattr(model, 'denoiser') and any(p.requires_grad for p in model.denoiser.parameters()):
            denoiser_ids = {id(p) for p in model.denoiser.parameters()}
            other_params  = [p for p in model.parameters() if id(p) not in denoiser_ids and p.requires_grad]
            denoiser_params = [p for p in model.denoiser.parameters() if p.requires_grad]
            param_groups = [
                {'params': other_params,   'lr': lr},
                {'params': denoiser_params, 'lr': lr * denoiser_lr_factor},
            ]
            print(f"Differential LRs — main: {lr}, denoiser: {lr * denoiser_lr_factor:.2e}")
        else:
            param_groups = [{'params': [p for p in model.parameters() if p.requires_grad], 'lr': lr}]

        self.optimizer = torch.optim.Adam(param_groups, weight_decay=1e-4)
        # Warm restarts: smooth cosine decay that resets periodically, works well
        # for fine-tuning where you want to escape local minima without diverging.
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2, eta_min=1e-7
        )

        # Mixed-precision scaler: runs forward/backward in float16 on the GPU,
        # cutting VRAM usage roughly in half and using Tensor Cores for 2-3x
        # faster matmul/conv ops.  Falls back to no-op on CPU.
        self._use_amp = (device == 'cuda')
        self.scaler = torch.amp.GradScaler('cuda', enabled=self._use_amp)

        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        for batch_index,(images,labels) in enumerate(train_loader):
            images,labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=self._use_amp):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            self.scaler.scale(loss).backward()
            # Unscale before clipping so the threshold is in the original scale
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
            num_batches += 1
            
            if batch_index % 10 == 0:
                print(f'Batch {batch_index}/{len(train_loader)}, Loss: {loss.item():.4f}')
                
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        return avg_loss
    
    def validate(self,val_loader):
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images,labels in val_loader:
                images,labels = images.to(self.device), labels.to(self.device)
                with torch.amp.autocast('cuda', enabled=self._use_amp):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu(). numpy())
                all_labels.extend(labels.cpu().numpy())
                
        avg_loss = total_loss / len(val_loader)
        accuracy = accuracy_score(all_labels,all_preds)
        
        self.val_losses.append(avg_loss)
        self.val_accuracies.append(accuracy)
        
        return avg_loss,accuracy
    
    def train(self, train_loader, val_loader, num_epochs=20, log_file='training_log.csv',
              checkpoint_every=5, start_epoch=0, initial_best_acc=0.0, run_name=''):
        print("Training Begins.....")

        # Append to existing log when resuming, otherwise write fresh header
        if start_epoch > 0:
            log_mode = 'a'
            print(f"Appending to existing log: {log_file}")
        else:
            log_mode = 'w'
            with open(log_file, 'w', newline='') as f:
                csv.writer(f).writerow(['epoch', 'train_loss', 'val_loss', 'val_accuracy', 'best_val_accuracy'])

        best_val_acc = initial_best_acc
        patience = 15
        patience_counter = 0
        total_epochs = start_epoch + num_epochs

        for epoch in range(start_epoch, total_epochs):
            print(f"\nEpoch {epoch+1}/{total_epochs}")
            print("_" * 30)

            train_loss = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)
            self.scheduler.step()

            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                best_path = f'best_model_{run_name}.pth' if run_name else 'best_fractal_model_adaptive_pooling.pth'
                torch.save(self.model.state_dict(), best_path)
                print(f"New best: {best_val_acc*100:.2f}%  — model saved → {best_path}")
            else:
                patience_counter += 1

            with open(log_file, log_mode, newline='') as f:
                log_mode = 'a'  # after first write always append
                csv.writer(f).writerow([epoch+1, f'{train_loss:.4f}', f'{val_loss:.4f}',
                                        f'{val_acc:.4f}', f'{best_val_acc:.4f}'])

            # Always overwrite a single "latest" file after every epoch so
            # training can resume from here even if stopped mid-run.
            if run_name:
                latest_path = f'latest_{run_name}.pth'
                torch.save({
                    'state_dict':   self.model.state_dict(),
                    'epoch':        epoch + 1,
                    'best_val_acc': best_val_acc,
                }, latest_path)

            # Periodic milestone checkpoint (kept permanently, not overwritten)
            if (epoch + 1) % checkpoint_every == 0:
                prefix = f'_{run_name}' if run_name else ''
                ckpt = f'checkpoint{prefix}_epoch{epoch+1}_{val_acc:.4f}.pth'
                torch.save(self.model.state_dict(), ckpt)
                print(f"Checkpoint saved: {ckpt}")

            if patience_counter >= patience:
                print(f"Early stopping after epoch {epoch+1}")
                break

            # Free unused memory after every epoch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        print(f"\nTraining complete. Best val accuracy: {best_val_acc*100:.2f}%")
        print(f"Full log saved to: {log_file}")
        return best_val_acc
    
    def plot_training_history(self):
        epochs  = range(1, len(self.train_losses) + 1)
        plt.figure(figsize=(12,4))
        
        plt.subplot(1,2,1)
        plt.plot(epochs, self.train_losses, 'b-', label='Training Loss')
        plt.plot(epochs, self.val_losses, 'r-', label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1,2,2)
        plt.plot(epochs, self.val_accuracies, 'g-', label='Validation Accuracy')
        plt.title('Validation Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.tight_layout()
        plt.show()