##########################################
#     Vision Transformer method         #
##########################################
# This code classify PSS curves using Vit model
# Giovana Ramon, Tiago Francisco, Lucas Soares, Othon Winter
# Python3

# ============================================
# IMPORTS
# ============================================
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
import torchvision.transforms as T
import timm
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import classification_report
import time

# Record the initial execution time
start_time = time.time()


# ============================================
# PARAMETERS
# ============================================
DATASET_DIR = "data3"  # Dataset directory
IMG_SIZE = 224         # Input image resolution
BATCH_SIZE = 32        # Number of images per batch
EPOCHS = 40            # Number of training epochs
NUM_CLASSES = 3        # Number of classification classes
LR = 1e-4              # Learning rate

# Dataset partitioning proportions
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.1
TEST_SPLIT = 0.2

# Select GPU if available, otherwise use CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)


# ============================================
# IMAGE TRANSFORMS
# ============================================

# Resize and normalize images for model input
train_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize([0.5]*3, [0.5]*3),
])

# Apply the same preprocessing during evaluation
eval_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize([0.5]*3, [0.5]*3),
])


# ============================================
# LOAD DATASET
# ============================================

# Load images and retrieve class names
base_ds = ImageFolder(DATASET_DIR)
CLASS_NAMES = base_ds.classes
print("Classes:", CLASS_NAMES)


# ============================================
# SPLIT DATASET
# ============================================

# Randomly shuffle dataset indices
num_samples = len(base_ds)
indices = np.random.permutation(num_samples)

# Define indices for each subset
train_end = int(TRAIN_SPLIT * num_samples)
val_end = train_end + int(VAL_SPLIT * num_samples)

train_indices = indices[:train_end]
val_indices = indices[train_end:val_end]
test_indices = indices[val_end:]


# ============================================
# CREATE DATASETS
# ============================================

# Create separate datasets to apply the appropriate transforms
train_ds = ImageFolder(DATASET_DIR, transform=train_transform)
val_ds = ImageFolder(DATASET_DIR, transform=eval_transform)
test_ds = ImageFolder(DATASET_DIR, transform=eval_transform)

# Select the corresponding samples for each subset
train_ds = Subset(train_ds, train_indices)
val_ds = Subset(val_ds, val_indices)
test_ds = Subset(test_ds, test_indices)

print(f"Train samples: {len(train_ds)}")
print(f"Val samples:   {len(val_ds)}")
print(f"Test samples:  {len(test_ds)}")


# ============================================
# DATALOADERS
# ============================================

# Load training images in shuffled batches
train_loader = DataLoader(train_ds,batch_size=BATCH_SIZE,shuffle=True,)

# Load validation and test images without shuffling
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,)
test_loader = DataLoader(test_ds,batch_size=BATCH_SIZE,shuffle=False,)

# ============================================
# VISION TRANSFORMER MODEL 
# ============================================

# Load a pretrained ViT-Tiny model with three output classes
model = timm.create_model(
    "vit_tiny_patch16_224",
    pretrained=True,
    num_classes=NUM_CLASSES,
    drop_rate=0.3,
    attn_drop_rate=0.2,
    drop_path_rate=0.1
)

# Move model to the selected device
model.to(device)


# ============================================
# LOSS FUNCTION AND OPTIMIZER
# ============================================

# Cross-entropy loss for multi-class classification
criterion = nn.CrossEntropyLoss()

# AdamW optimizer with weight decay regularization
optimizer = torch.optim.AdamW( model.parameters(), lr=LR, weight_decay=1e-4)


# ============================================
# TRAINING AND EVALUATION FUNCTIONS
# ============================================

def train_one_epoch(model, loader):
    """Train the model for one epoch."""

    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        # Forward pass and loss calculation
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)

        # Backpropagation and parameter update
        loss.backward()
        optimizer.step()

        # Accumulate loss and correctly classified samples
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader):
    """Evaluate the model without updating its parameters."""

    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        # Forward pass
        logits = model(x)
        loss = criterion(logits, y)

        # Accumulate evaluation metrics
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def get_predictions(model, loader):
    """Return true and predicted labels for all samples."""

    model.eval()
    y_true, y_pred = [], []

    for x, y in loader:
        x = x.to(device)

        # Obtain predicted classes
        logits = model(x)
        preds = logits.argmax(1).cpu().numpy()

        y_true.extend(y.numpy())
        y_pred.extend(preds)

    return np.array(y_true), np.array(y_pred)


# ============================================
# MODEL TRAINING
# ============================================

train_losses, val_losses = [], []

for epoch in range(EPOCHS):

    # Train and validate the model
    train_loss, train_acc = train_one_epoch(model, train_loader)
    val_loss, val_acc = evaluate(model, val_loader)

    # Store losses for visualization
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print(f"Epoch {epoch+1:02d} | "f"Train acc: {train_acc:.4f} | "f"Val acc: {val_acc:.4f}" )

# ============================================
# LOSS CURVES
# ============================================

# Compare training and validation losses across epochs
plt.figure(figsize=(7, 4))
plt.plot(train_losses, label="Train loss")
plt.plot(val_losses, label="Val loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(False)
plt.legend()
plt.tight_layout()

plt.savefig("loss_curve_tiny.png")
plt.show()


# ============================================
# FINAL TEST EVALUATION
# ============================================

# Evaluate the final model on the independent test set
test_loss, test_acc = evaluate(model, test_loader)
print(f"Final test accuracy: {test_acc:.4f}")


# ============================================
# CLASSIFICATION REPORT
# ============================================

# Generate predictions and calculate class-wise metrics
y_true, y_pred = get_predictions(model, test_loader)

print(classification_report(y_true,y_pred,target_names=CLASS_NAMES,digits=4,zero_division=0))

# ============================================
# CONFUSION MATRIX
# ============================================

# Compare true and predicted labels
cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=CLASS_NAMES)

disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix (Test)")
plt.tight_layout()

plt.savefig("confusion_matrix_tiny.png")
plt.show()


# ============================================
# SAVE MODEL
# ============================================

# Save model parameters, optimizer state, and final epoch
torch.save({
    "epoch": epoch,
    "model_state": model.state_dict(),
    "optimizer_state": optimizer.state_dict()
}, "checkpoint.pth")

print("Model saved in checkpoint.pth")


# ============================================
# EXECUTION TIME
# ============================================

# Calculate total execution time in minutes
total_time = time.time() - start_time
print(f"\nTotal training time: {total_time/60:.2f} minutes")
