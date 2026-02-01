import argparse
import os
import glob
import pandas as pd
from ultralytics import YOLO
import cv2
from datetime import datetime
import sys

def parse_arguments():
    parser = argparse.ArgumentParser(description='Traffic Camera Analysis (Vision Module)')
    parser.add_argument('--mode', type=str, choices=['test', 'full'], required=True,
                        help='Mode: "test" for 20 images, "full" for whole dataset')
    parser.add_argument('--source', type=str, default=None,
                        help='Path to image directory')
    return parser.parse_args()

def determine_traffic_density(vehicle_count):
    if vehicle_count < 5:
        return 'Low'
    elif 5 <= vehicle_count <= 15:
        return 'Medium'
    else:
        return 'High'

def process_images(mode, source_dir):
    # Determine script directory for relative paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_csv_path = os.path.join(script_dir, 'vehicle_count_data.csv')
    model_path = os.path.join(script_dir, 'yolov8n.pt')
    output_images_dir = os.path.join(script_dir, 'output_images')

    # Default path logic if source not provided
    if source_dir is None:
        # Try to find the path automatically based on known structure
        # Assuming script is in src/vision, so root is two levels up
        project_root = os.path.dirname(os.path.dirname(script_dir))
        base_dir_100k = os.path.join(project_root, 'archive', 'bdd100k', 'bdd100k', 'images', '100k')
        
        # We want to look into train, val, and test
        source_dirs = []
        if os.path.exists(base_dir_100k):
            for sub in ['train', 'val', 'test']:
                path = os.path.join(base_dir_100k, sub)
                if os.path.exists(path):
                    source_dirs.append(path)
        
        # Fallback check for 10k folder if 100k is empty or missing
        if not source_dirs:
             base_dir_10k = os.path.join(project_root, 'archive', 'bdd100k', 'bdd100k', 'images', '10k')
             if os.path.exists(base_dir_10k):
                for sub in ['train', 'val', 'test']:
                    path = os.path.join(base_dir_10k, sub)
                    if os.path.exists(path):
                        source_dirs.append(path)

        if not source_dirs:
            print(f"Error: Could not automatically locate images in {base_dir_100k}. Please use --source.")
            sys.exit(1)
    else:
        source_dirs = [source_dir]

    print(f"Loading images from: {source_dirs}")
    
    # Get list of images
    image_extensions = ['*.jpg', '*.jpeg', '*.png']
    image_files = []
    
    for s_dir in source_dirs:
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(s_dir, ext)))
    
    if not image_files:
        print(f"No images found in directories.")
        sys.exit(1)
    
    # Set limit based on mode
    if mode == 'test':
        image_files = image_files[:20]
        print(f"Test mode: Processing {len(image_files)} images.")
        # Create output directory for annotated images
        os.makedirs(output_images_dir, exist_ok=True)
        print(f"Saving annotated images to: {output_images_dir}")
    else:
        print(f"Full mode: Processing {len(image_files)} images.")

    # Load YOLOv8 model
    try:
        print(f"Loading YOLOv8 model from {model_path} (or downloading)...")
        # YOLO will download to current dir if not found, let's force it to resolve relative to script if possible or just use name
        # If we want to store it in src/vision, we should specify that path. 
        # However, ultralytics might download to strict locations. 
        # Let's try to just use the name, but if we want to SAVE it there, we might need to move it.
        # Simplest: just run it. If it downloads, it downloads. 
        model = YOLO('yolov8n.pt') 
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    results_data = []

    print("Starting inference...")
    for idx, img_path in enumerate(image_files):
        try:
            filename = os.path.basename(img_path)
            # Run inference
            results = model(img_path, verbose=False)
            
            # Initialize counts
            counts = {
                'car': 0,
                'truck': 0,
                'bus': 0,
                'person': 0
            }
            
            # Process detections
            for result in results:
                # Save annotated image in test mode
                if mode == 'test':
                    save_path = os.path.join(output_images_dir, filename)
                    result.save(filename=save_path)

                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    class_name = model.names[cls_id]
                    
                    if class_name in counts:
                        counts[class_name] += 1
                    # Map other vehicle types if necessary, e.g. 'van' -> 'car' if model supports it
                    # COCO classes: 2=car, 5=bus, 7=truck, 0=person

            total_vehicles = counts['car'] + counts['truck'] + counts['bus']
            
            density = determine_traffic_density(total_vehicles)
            
            # Intersection ID is derived from filename for now
            intersection_id = os.path.splitext(filename)[0]
            
            record = {
                'timestamp': datetime.now().isoformat(), # Using current time as processing time
                'intersection_id': intersection_id,
                'num_cars': counts['car'],
                'num_trucks': counts['truck'], 
                'num_pedestrians': counts['person'],
                'traffic_density': density
            }
            
            results_data.append(record)
            
            if (idx + 1) % 10 == 0:
                print(f"Processed {idx + 1}/{len(image_files)} images...")

        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

    # Create DataFrame and save
    df = pd.DataFrame(results_data)
    df.to_csv(output_csv_path, index=False)
    print(f"\nProcessing complete. Data saved to {output_csv_path}")
    print(df.head())

if __name__ == "__main__":
    args = parse_arguments()
    process_images(args.mode, args.source)
