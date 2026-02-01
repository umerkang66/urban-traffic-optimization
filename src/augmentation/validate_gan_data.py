"""
Quick GAN validation script - Run this to check your augmented data
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.augmentation.gan_validator import GANDataValidator


def quick_validate(
    real_data_path: str = None, synthetic_data_path: str = None, output_dir: str = None
):
    """Quick validation with default paths"""

    # Default paths - adjust if needed
    real_data_path = real_data_path or "data/traffic/vehicle_counts.csv"
    synthetic_data_path = (
        synthetic_data_path or "data/augmented/vehicle_count_augmented_data.csv"
    )
    output_dir = output_dir or "reports/gan_validation"

    # Check if files exist
    if not Path(real_data_path).exists():
        print(f"Real data not found at: {real_data_path}")
        print("Please provide the correct path to your original traffic data")
        return

    if not Path(synthetic_data_path).exists():
        print(f"Synthetic data not found at: {synthetic_data_path}")
        print("Please provide the correct path to your GAN-generated data")
        return

    # Run validation
    validator = GANDataValidator(
        real_data_path=real_data_path,
        synthetic_data_path=synthetic_data_path,
        output_dir=output_dir,
    )

    summary = validator.validate_all()

    # Recommendations based on results
    print("\n" + "=" * 60)
    print("RECOMMENDATIONS")
    print("=" * 60)

    if summary["overall_score"] < 0.5:
        print(
            """
⚠️  GAN data quality is LOW. Consider:
1. Training GAN for more epochs
2. Adjusting learning rate (try lower: 0.0001)
3. Increasing discriminator training steps
4. Adding gradient penalty (WGAN-GP)
5. Checking for mode collapse (limited diversity)
"""
        )
    elif summary["overall_score"] < 0.7:
        print(
            """
⚡ GAN data quality is ACCEPTABLE but could improve:
1. Fine-tune hyperparameters
2. Add more real training data
3. Use conditional GAN for better control
4. Check specific failing tests for targeted fixes
"""
        )
    else:
        print(
            """
✅ GAN data quality is GOOD!
- Safe to use for training downstream models
- Consider generating more samples for augmentation
- Monitor for any drift during training
"""
        )

    return summary


def main():
    """Main entry point with argument parsing"""
    parser = argparse.ArgumentParser(description="Validate GAN-generated traffic data")
    parser.add_argument(
        "--real-data",
        type=str,
        default="data/traffic/vehicle_counts.csv",
        help="Path to real data CSV",
    )
    parser.add_argument(
        "--synthetic-data",
        type=str,
        default="data/augmented/vehicle_count_augmented_data.csv",
        help="Path to synthetic/augmented data CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports/gan_validation",
        help="Output directory for reports",
    )

    args = parser.parse_args()

    return quick_validate(
        real_data_path=args.real_data,
        synthetic_data_path=args.synthetic_data,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

# python -m src.augmentation.validate_gan_data --real-data src/vision/vehicle_count_data.csv --synthetic-data src/vision/vehicle_count_augmented_data.csv --output-dir reports/gan_validation
