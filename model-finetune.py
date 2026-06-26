import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from Fractal_CNN import FractalCNN
from AIDetectionDataset import CustomAIDetectionDataset
import FractalTrainer
from main import get_file_lists_and_split


def continue_training(pretrained_model_path, new_data_path, num_epochs=30):
    # Build model with frozen denoiser so load_state_dict works cleanly,
    # then manually unfreeze it for task-specific fine-tuning.
    model = FractalCNN(num_fractal_levels=3, hidden_channels=32, num_classes=2,
                       freeze_denoiser=True)
    model.load_state_dict(torch.load(pretrained_model_path, map_location='cpu'))

    # Unfreeze the denoiser so it can adapt from its Gaussian-denoising prior
    # toward AI-artifact detection.  A much smaller LR (see trainer) prevents
    # the pretrained weights from being destroyed.
    for param in model.denoiser.parameters():
        param.requires_grad = True
    print("Denoiser unfrozen — will fine-tune with differential LR.")

    file_splits = get_file_lists_and_split(new_data_path, max_total_images=2800)

    train_dataset = CustomAIDetectionDataset(
        real_paths=file_splits['train']['real'],
        fake_paths=file_splits['train']['fake'],
        augment=True,
    )
    val_dataset = CustomAIDetectionDataset(
        real_paths=file_splits['val']['real'],
        fake_paths=file_splits['val']['fake'],
        augment=False,
    )

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=16, shuffle=False,
                              num_workers=4, pin_memory=True)
    print(f"New data loaded: {len(train_dataset)} train, {len(val_dataset)} val")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainer = FractalTrainer.FractalTrainer(
        model,
        device=device,
        lr=0.0001,
        denoiser_lr_factor=0.1,   # denoiser trains at 1e-5 — gentle adaptation
    )

    print(f"Starting fine-tuning for {num_epochs} epochs")
    best_accuracy = trainer.train(train_loader, val_loader, num_epochs=num_epochs)

    improved_model_name = f"fractal_cnn_finetuned_{best_accuracy:.4f}.pth"
    torch.save(model.state_dict(), improved_model_name)

    print(f"\nFINE-TUNING COMPLETE")
    print(f"Improved model saved: {improved_model_name}")
    print(f"Best accuracy: {best_accuracy:.4f}")

    return model, trainer


if __name__ == "__main__":
    PRETRAINED_MODEL = "fractal_cnn_80000imgs_0.7432.pth"

    NEW_DATA_PATH = r"D:\Projects\Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum\archive\data\train"

    improved_model, trainer = continue_training(
        PRETRAINED_MODEL,
        NEW_DATA_PATH,
        num_epochs=30,
    )
