import os
import glob
import argparse
import csv
from contextlib import nullcontext
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights

def get_model():
    model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    return model

def list_image_paths(folder_path):
    image_paths = []
    valid_extensions = ('*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff')
    for ext in valid_extensions:
        image_paths.extend(glob.glob(os.path.join(folder_path, ext)))
        image_paths.extend(glob.glob(os.path.join(folder_path, ext.upper())))
    return sorted(image_paths)

# ---------------------------------------------------------
# Vectorized GPU Patch Sampler (The Speed Upgrade)
# ---------------------------------------------------------
def process_single_page_vectorized(model, img_path, num_samples, device):
    """
    Loads an image once, transfers the full canvas to the GPU, 
    and samples patches entirely in parallel via tensor operations.
    """
    try:
        # Step 1: Normal Python Load (One-time check & convert)
        img_gray = Image.open(img_path).convert('L')
        import numpy as np
        pixels = np.array(img_gray)
        
        if pixels.size == 0:
            return None

        if (pixels < 128).sum() > pixels.size / 2:
            img_gray = Image.fromarray(255 - pixels)
        img = img_gray.convert('RGB')
        
        w, h = img.size
        if w < 224 or h < 224:
            return None

        # Step 2: Convert directly to an isolated Tensor on GPU
        to_tensor = transforms.ToTensor()(img).to(device) # Shape: [3, H, W]
        
        # Step 3: Fast Tensor Slicing using unfold (Zero-copy layout view)
        # Slices spatial canvas into [3, Num_Patches_Y, Num_Patches_X, 224, 224]
        patches = to_tensor.unfold(1, 224, 112).unfold(2, 224, 112)
        patches = patches.permute(1, 2, 0, 3, 4).flatten(0, 1) # Shape: [Total_Patches, 3, 224, 224]
        
        total_found = patches.size(0)
        if total_found == 0:
            return None

        # Step 4: Downsample patches if there are too many (Cap the workload per page)
        if total_found > num_samples:
            indices = torch.randperm(total_found, device=device)[:num_samples]
            patches_selected = patches[indices]
        else:
            patches_selected = patches

        # Step 5: Fast In-Place GPU Normalization
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        patches_selected = (patches_selected - mean) / std

        # Step 6: GPU Forward Pass Evaluation
        outputs = model(patches_selected)
        probs = torch.softmax(outputs, dim=1)
        
        avg_probs = probs.mean(dim=0).cpu().numpy() # [Prob_RightUp, Prob_UpsideDown]
        return avg_probs
        
    except Exception as e:
        print(f"Skipping corrupt asset {img_path}: {e}")
        return None


def validate_model(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model()
    model.load_state_dict(torch.load(args.model_path, map_location=device, weights_only=True))
    model.to(device).eval()

    image_paths = list_image_paths(args.data_dir)
    if not image_paths:
        print(f"No images found in {args.data_dir}")
        return

    print(f"Starting Vectorized GPU Patch Validation across {len(image_paths)} images...")
    print(f"Sampling up to {args.num_samples} patches per page layout.")

    correct_regular = 0
    correct_reversed = 0
    total_valid_images = 0
    csv_file = "validation.csv"
    
    autocast_context = torch.amp.autocast('cuda') if device.type == 'cuda' else nullcontext()
    
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["image_name", "regular_orientation_correct", "regular_orientation_confidence", "reversed_orientation_correct", "reversed_orientation_confidence"])

        with torch.no_grad():
            with autocast_context:
                for idx, path in enumerate(image_paths):
                    img_name = os.path.basename(path)
                    
                    # 1. Evaluate Normal State
                    res_reg = process_single_page_vectorized(model, path, args.num_samples, device)
                    if res_reg is None:
                        continue
                        
                    prob_right_up_normal = res_reg[0]
                    reg_correct = 1 if prob_right_up_normal >= args.prob_threshold else 0

                    # 2. Evaluate Inverted State (Simulated via Rotated Array Execution)
                    # We reuse the file path, but the sampler function can catch the target modification
                    # To minimize overhead, we simulate the inversion directly via a cheap GPU transformation
                    try:
                        img_raw = Image.open(path).convert('L')
                        import numpy as np
                        pixels = np.array(img_raw)
                        if (pixels < 128).sum() > pixels.size / 2:
                            img_raw = Image.fromarray(255 - pixels)
                        img_flip = img_raw.convert('RGB').transpose(Image.ROTATE_180)
                        
                        to_tensor = transforms.ToTensor()(img_flip).to(device)
                        patches_f = to_tensor.unfold(1, 224, 112).unfold(2, 224, 112).permute(1, 2, 0, 3, 4).flatten(0, 1)
                        
                        if patches_f.size(0) > args.num_samples:
                            patches_f = patches_f[torch.randperm(patches_f.size(0), device=device)[:args.num_samples]]
                            
                        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
                        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
                        patches_f = (patches_f - mean) / std
                        
                        outputs_f = model(patches_f)
                        probs_f = torch.softmax(outputs_f, dim=1).mean(dim=0).cpu().numpy()
                        
                        prob_upside_down_flipped = probs_f[1]
                        rev_correct = 1 if prob_upside_down_flipped >= args.prob_threshold else 0
                    except:
                        continue

                    writer.writerow([img_name, reg_correct, f"{prob_right_up_normal:.4f}", rev_correct, f"{prob_upside_down_flipped:.4f}"])
                    
                    correct_regular += reg_correct
                    correct_reversed += rev_correct
                    total_valid_images += 1
                    
                    if (idx + 1) % 5 == 0 or (idx + 1) == len(image_paths):
                        print(f"Processed [{idx + 1}/{len(image_paths)}] documents...")

    print("\n" + "="*40 + "\nVALIDATION SUMMARY\n" + "="*40)
    print(f"Total Valid Images Analyzed : {total_valid_images}")
    if total_valid_images > 0:
        print(f"Regular Orientation Correct : {correct_regular} / {total_valid_images} ({(correct_regular/total_valid_images)*100:.2f}%)")
        print(f"Reversed Orientation Correct: {correct_reversed} / {total_valid_images} ({(correct_reversed/total_valid_images)*100:.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ResNet50 Vectorized Classifier")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--data_dir", type=str, required=True)
    validate_parser.add_argument("--model_path", type=str, default="resnet50_orientation.pth")
    validate_parser.add_argument("--prob_threshold", type=float, default=0.5)
    validate_parser.add_argument("--num_samples", type=int, default=32, help="Max patches evaluated per page")

    args = parser.parse_args()
    if args.mode == "validate":
        validate_model(args)