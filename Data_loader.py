"""
Enhanced Data Loading with IAT Pre-processing
"""

import os
import json
import time
import numpy as np
import cv2
import imageio.v2 as imageio


def load_transforms(json_path):
    """Load camera parameters from transforms.json"""
    with open(json_path, "r") as f:
        meta = json.load(f)
    return meta


def build_image_index(folder_path):
    """Create fast lookup: filename stem -> full path"""
    index = {}
    
    if not os.path.exists(folder_path):
        return index
    
    for fname in os.listdir(folder_path):
        if fname.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")):
            stem = os.path.splitext(fname)[0]
            index[stem] = os.path.join(folder_path, fname)
    
    return index


def load_image_with_retry(image_path, max_retries=3):
    """
    Load image with retry logic to handle file system issues
    
    Args:
        image_path: path to image file
        max_retries: maximum number of retry attempts
    
    Returns:
        img: numpy array or None if failed
    """
    for attempt in range(max_retries):
        try:
            img = imageio.imread(image_path)
            return img
        except (OSError, IOError) as e:
            if attempt < max_retries - 1:
                print(f"  Retry {attempt + 1}/{max_retries} for {os.path.basename(image_path)}")
                time.sleep(1)
            else:
                print(f"  FAILED to load {os.path.basename(image_path)} after {max_retries} attempts")
                return None
    
    return None


def load_image_pair(high_index, low_index, file_path, downscale=4, max_retries=3):
    """
    Load matched high-light and low-light image pair
    
    Args:
        high_index: dict mapping stems to high-light image paths
        low_index: dict mapping stems to low-light image paths
        file_path: file path from transforms.json
        downscale: downscaling factor
        max_retries: max retry attempts
    
    Returns:
        high_img: (H, W, 3) float32 in [0,1]
        low_img: (H, W, 3) float32 in [0,1]
    """
    stem = os.path.splitext(os.path.basename(file_path))[0]
    
    high_path = high_index.get(stem)
    low_path = low_index.get(stem)
    
    if high_path is None or low_path is None:
        raise FileNotFoundError(f"Cannot find image pair for: {file_path} (stem: {stem})")
    
    # Load images with retry
    high_img = load_image_with_retry(high_path, max_retries)
    low_img = load_image_with_retry(low_path, max_retries)
    
    if high_img is None or low_img is None:
        raise IOError(f"Failed to load images for stem: {stem}")
    
    # Handle grayscale
    if high_img.ndim == 2:
        high_img = np.stack((high_img,) * 3, axis=-1)
    if low_img.ndim == 2:
        low_img = np.stack((low_img,) * 3, axis=-1)
    
    # Remove alpha channel if present
    if high_img.shape[-1] == 4:
        high_img = high_img[..., :3]
    if low_img.shape[-1] == 4:
        low_img = low_img[..., :3]
    
    # Downscale to save memory
    if downscale > 1:
        h, w = high_img.shape[:2]
        new_w = w // downscale
        new_h = h // downscale
        
        high_img = cv2.resize(high_img, (new_w, new_h))
        low_img = cv2.resize(low_img, (new_w, new_h))
    
    # Normalize to [0,1]
    high_img = high_img.astype(np.float32) / 255.0
    low_img = low_img.astype(np.float32) / 255.0
    
    return high_img, low_img


def load_all_images_with_poses(scene_path, downscale=4, max_retries=3):
    """
    Load ALL images with poses from transforms_train.json
    
    Args:
        scene_path: path to scene directory
        downscale: downscaling factor
        max_retries: max retry attempts per image
    
    Returns:
        all_high: (N, H, W, 3) high-light images
        all_low: (N, H, W, 3) low-light images
        all_poses: (N, 4, 4) camera poses
        focal: focal length
        H, W: image dimensions
    """
    json_path = os.path.join(scene_path, "transforms_train.json")
    
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"transforms_train.json not found in {scene_path}")
    
    meta = load_transforms(json_path)
    frames = meta["frames"]
    
    high_folder = os.path.join(scene_path, "high")
    low_folder = os.path.join(scene_path, "low")
    
    # Build image indices
    high_index = build_image_index(high_folder)
    low_index = build_image_index(low_folder)
    
    print(f"\nLoading all images from {os.path.basename(scene_path)}...")
    print(f"  High folder: {len(high_index)} images")
    print(f"  Low folder:  {len(low_index)} images")
    print(f"  Frames in transforms: {len(frames)}")
    
    # Load all frames
    all_high, all_low, all_poses = [], [], []
    failed_count = 0
    
    for i, frame in enumerate(frames):
        file_path = frame.get("file_path", frame.get("filename", ""))
        
        try:
            high_img, low_img = load_image_pair(
                high_index, low_index, file_path, downscale, max_retries
            )
            
            pose = np.array(frame["transform_matrix"], dtype=np.float32)
            
            all_high.append(high_img)
            all_low.append(low_img)
            all_poses.append(pose)
            
            # Progress indicator
            if (i + 1) % 10 == 0:
                print(f"  Loaded {i + 1}/{len(frames)} images...")
        
        except (FileNotFoundError, IOError) as e:
            failed_count += 1
            print(f"  Warning: Skipping frame {i}: {e}")
            continue
    
    if len(all_high) == 0:
        raise ValueError("No images loaded — all frames failed!")
    
    if failed_count > 0:
        print(f"\nWarning: {failed_count} images failed to load")
    
    # Stack into arrays
    all_high = np.stack(all_high, axis=0)
    all_low = np.stack(all_low, axis=0)
    all_poses = np.stack(all_poses, axis=0)
    
    # Calculate focal length
    H, W = all_high[0].shape[:2]
    camera_angle_x = meta.get("camera_angle_x", np.deg2rad(60.0))
    focal = 0.5 * W / np.tan(0.5 * camera_angle_x)
    
    print(f"Successfully loaded {len(all_high)} total images")
    print(f"  Image size: {H}x{W}, Focal: {focal:.2f}")
    
    return all_high, all_low, all_poses, focal, H, W


def create_custom_split(all_high, all_low, all_poses, test_ratio, random_seed, min_test):
    """
    Create custom train/test split
    
    Args:
        all_high, all_low, all_poses: full dataset
        test_ratio: fraction for test set
        random_seed: random seed for reproducibility
        min_test: minimum number of test images
    
    Returns:
        train_data: (train_high, train_low, train_poses)
        test_data: (test_high, test_low, test_poses)
    """
    np.random.seed(random_seed)
    
    n_total = all_high.shape[0]
    n_test = max(int(n_total * test_ratio), min_test)
    
    indices = np.random.permutation(n_total)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    # Split data
    train_high = all_high[train_indices]
    train_low = all_low[train_indices]
    train_poses = all_poses[train_indices]
    
    test_high = all_high[test_indices]
    test_low = all_low[test_indices]
    test_poses = all_poses[test_indices]
    
    print("\nSplit created:")
    print(f"  Train: {train_high.shape[0]} images")
    print(f"  Test:  {test_high.shape[0]} images")
    
    return (
        train_high, train_low, train_poses,
    ), (
        test_high, test_low, test_poses,
    )


def apply_iat_preprocessing(low_imgs, iat_preprocessor, batch_size=4):
    """
    Apply IAT pre-processing to low-light images
    
    Args:
        low_imgs: (N, H, W, 3) low-light images in [0, 1]
        iat_preprocessor: IATPreprocessor instance
        batch_size: process in batches to save memory
    
    Returns:
        enhanced_imgs: (N, H, W, 3) pre-processed images in [0, 1]
    """
    if iat_preprocessor is None:
        return low_imgs
    
    print("\nApplying IAT pre-processing...")
    n_images = low_imgs.shape[0]
    enhanced_list = []
    
    for i in range(0, n_images, batch_size):
        end_idx = min(i + batch_size, n_images)
        batch = low_imgs[i:end_idx]
        
        batch_enhanced = iat_preprocessor.preprocess_batch(batch)
        enhanced_list.append(batch_enhanced)
        
        if (end_idx) % 20 == 0:
            print(f"  Processed {end_idx}/{n_images} images...")
    
    enhanced_imgs = np.concatenate(enhanced_list, axis=0)
    
    print(f"IAT pre-processing complete!")
    print(f"  Mean brightness before: {low_imgs.mean():.4f}")
    print(f"  Mean brightness after: {enhanced_imgs.mean():.4f}")
    
    return enhanced_imgs


def load_scene_with_iat(scene_path, test_ratio, random_seed, min_test, 
                        downscale=4, iat_preprocessor=None):
    """
    Main function: load scene with IAT pre-processing and custom train/test split
    
    Args:
        scene_path: path to scene directory
        test_ratio: fraction for test set
        random_seed: random seed
        min_test: minimum test images
        downscale: downscaling factor
        iat_preprocessor: IATPreprocessor instance (None to skip)
    
    Returns:
        train_data: (train_high, train_low_enhanced, train_poses)
        test_data: (test_high, test_low_enhanced, test_poses)
        img_info: (H, W, focal)
    """
    # Load all images
    all_high, all_low, all_poses, focal, H, W = load_all_images_with_poses(
        scene_path, downscale
    )
    
    # Apply IAT pre-processing to low-light images
    if iat_preprocessor is not None:
        all_low_enhanced = apply_iat_preprocessing(all_low, iat_preprocessor)
    else:
        print("\nSkipping IAT pre-processing (disabled)")
        all_low_enhanced = all_low
    
    # Create custom split
    train_data, test_data = create_custom_split(
        all_high, all_low_enhanced, all_poses,
        test_ratio, random_seed, min_test
    )
    
    return train_data, test_data, (H, W, focal)


if __name__ == "__main__":
    # Test data loading
    import sys
    
    if len(sys.argv) > 1:
        scene_path = sys.argv[1]
    else:
        scene_path = "./data/LOM_full/chair"
    
    print(f"Testing enhanced data loader with scene: {scene_path}")
    
    if not os.path.exists(scene_path):
        print(f"Scene path not found: {scene_path}")
        print("Please provide a valid scene path as argument")
        sys.exit(1)
    
    # Test without IAT first
    (train_high, train_low, train_poses), \
    (test_high, test_low, test_poses), \
    (H, W, focal) = load_scene_with_iat(
        scene_path,
        test_ratio=0.27,
        random_seed=42,
        min_test=10,
        downscale=4,
        iat_preprocessor=None
    )
    
    print("\n" + "=" * 80)
    print("Data loading test successful!")
    print(f"  Train: {train_high.shape}")
    print(f"  Test: {test_high.shape}")
    print(f"  Image size: {H}x{W}")
    print(f"  Focal: {focal:.2f}")
