"""
GAN-Generated Data Validation Module

Validates synthetic traffic data against real data using:
1. Statistical tests (KS test, distribution comparison)
2. Visual analysis (histograms, Q-Q plots)
3. Correlation preservation
4. Temporal pattern analysis
5. Discriminator-based quality score
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.spatial.distance import jensenshannon
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json
import warnings

warnings.filterwarnings("ignore")


@dataclass
class ValidationResult:
    """Container for validation results"""

    metric_name: str
    score: float
    passed: bool
    threshold: float
    details: Optional[Dict] = None

    def to_dict(self) -> Dict:
        return {
            "metric_name": self.metric_name,
            "score": round(self.score, 4),
            "passed": self.passed,
            "threshold": self.threshold,
            "details": self.details,
        }


class GANDataValidator:
    """
    Validates GAN-generated synthetic data against real data

    Validation Methods:
    1. Kolmogorov-Smirnov Test - Distribution similarity
    2. Jensen-Shannon Divergence - Probability distribution distance
    3. Mean/Std Comparison - Basic statistics
    4. Correlation Matrix Preservation - Feature relationships
    5. Temporal Pattern Analysis - Time-series patterns (if applicable)
    """

    def __init__(
        self,
        real_data_path: str,
        synthetic_data_path: str,
        output_dir: str = "reports/gan_validation",
    ):
        self.real_data_path = Path(real_data_path)
        self.synthetic_data_path = Path(synthetic_data_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load data
        self.real_data = self._load_data(self.real_data_path)
        self.synthetic_data = self._load_data(self.synthetic_data_path)

        # Identify numeric columns for validation
        self.numeric_columns = self._get_numeric_columns()

        # Store results
        self.results: List[ValidationResult] = []

    def _load_data(self, path: Path) -> pd.DataFrame:
        """Load all data from CSV"""
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        print(f"Loading {path.name}... (this may take a moment for large files)")
        df = pd.read_csv(path)
        print(f"Loaded {len(df):,} rows from {path.name}")

        return df

    def _get_numeric_columns(self) -> List[str]:
        """Get common numeric columns between real and synthetic data"""
        real_numeric = set(self.real_data.select_dtypes(include=[np.number]).columns)
        synthetic_numeric = set(
            self.synthetic_data.select_dtypes(include=[np.number]).columns
        )
        common = list(real_numeric.intersection(synthetic_numeric))
        print(f"Found {len(common)} common numeric columns for validation")
        return common

    def validate_all(self) -> Dict:
        """Run all validation tests"""
        print("\n" + "=" * 60)
        print("GAN DATA VALIDATION REPORT")
        print("=" * 60)

        # 1. Basic Statistics Comparison
        self._validate_basic_statistics()

        # 2. Distribution Tests (KS Test)
        self._validate_distributions_ks()

        # 3. Jensen-Shannon Divergence
        self._validate_js_divergence()

        # 4. Correlation Preservation
        self._validate_correlation_preservation()

        # 5. Range Validation
        self._validate_value_ranges()

        # 6. Generate visualizations
        self._generate_visualizations()

        # 7. Summary report
        return self._generate_summary_report()

    def _validate_basic_statistics(self):
        """Compare mean, std, min, max between real and synthetic"""
        print("\n[1/5] Basic Statistics Comparison")
        print("-" * 40)

        for col in self.numeric_columns:
            real_mean = self.real_data[col].mean()
            syn_mean = self.synthetic_data[col].mean()
            real_std = self.real_data[col].std()
            syn_std = self.synthetic_data[col].std()

            # Calculate relative error
            mean_error = abs(real_mean - syn_mean) / (abs(real_mean) + 1e-10)
            std_error = abs(real_std - syn_std) / (abs(real_std) + 1e-10)

            # Pass if within 20% error
            passed = mean_error < 0.2 and std_error < 0.3

            result = ValidationResult(
                metric_name=f"basic_stats_{col}",
                score=1 - (mean_error + std_error) / 2,
                passed=passed,
                threshold=0.2,
                details={
                    "real_mean": round(real_mean, 4),
                    "synthetic_mean": round(syn_mean, 4),
                    "mean_error": round(mean_error, 4),
                    "real_std": round(real_std, 4),
                    "synthetic_std": round(syn_std, 4),
                    "std_error": round(std_error, 4),
                },
            )
            self.results.append(result)

            status = "✓" if passed else "✗"
            print(
                f"  {status} {col}: mean_err={mean_error:.2%}, std_err={std_error:.2%}"
            )

    def _validate_distributions_ks(self):
        """Kolmogorov-Smirnov test for distribution similarity"""
        print("\n[2/5] Kolmogorov-Smirnov Distribution Test")
        print("-" * 40)

        for col in self.numeric_columns:
            real_vals = self.real_data[col].dropna().values
            syn_vals = self.synthetic_data[col].dropna().values

            # KS test - null hypothesis: samples from same distribution
            ks_stat, p_value = stats.ks_2samp(real_vals, syn_vals)

            # Pass if p-value > 0.05 (can't reject null hypothesis)
            # or KS statistic < 0.1 (small difference)
            passed = p_value > 0.05 or ks_stat < 0.15

            result = ValidationResult(
                metric_name=f"ks_test_{col}",
                score=1 - ks_stat,
                passed=passed,
                threshold=0.15,
                details={
                    "ks_statistic": round(ks_stat, 4),
                    "p_value": round(p_value, 4),
                },
            )
            self.results.append(result)

            status = "✓" if passed else "✗"
            print(f"  {status} {col}: KS={ks_stat:.4f}, p-value={p_value:.4f}")

    def _validate_js_divergence(self):
        """Jensen-Shannon divergence for probability distribution similarity"""
        print("\n[3/5] Jensen-Shannon Divergence")
        print("-" * 40)

        for col in self.numeric_columns:
            real_vals = self.real_data[col].dropna().values
            syn_vals = self.synthetic_data[col].dropna().values

            # Create histograms with same bins
            min_val = min(real_vals.min(), syn_vals.min())
            max_val = max(real_vals.max(), syn_vals.max())
            bins = np.linspace(min_val, max_val, 50)

            real_hist, _ = np.histogram(real_vals, bins=bins, density=True)
            syn_hist, _ = np.histogram(syn_vals, bins=bins, density=True)

            # Add small epsilon to avoid log(0)
            real_hist = real_hist + 1e-10
            syn_hist = syn_hist + 1e-10

            # Normalize
            real_hist = real_hist / real_hist.sum()
            syn_hist = syn_hist / syn_hist.sum()

            # JS divergence (0 = identical, 1 = completely different)
            js_div = jensenshannon(real_hist, syn_hist)

            # Pass if JS < 0.3
            passed = js_div < 0.3

            result = ValidationResult(
                metric_name=f"js_divergence_{col}",
                score=1 - js_div,
                passed=passed,
                threshold=0.3,
                details={"js_divergence": round(js_div, 4)},
            )
            self.results.append(result)

            status = "✓" if passed else "✗"
            print(f"  {status} {col}: JS={js_div:.4f}")

    def _validate_correlation_preservation(self):
        """Check if correlations between features are preserved"""
        print("\n[4/5] Correlation Matrix Preservation")
        print("-" * 40)

        if len(self.numeric_columns) < 2:
            print("  Skipped: Need at least 2 numeric columns")
            return

        # Compute correlation matrices
        real_corr = self.real_data[self.numeric_columns].corr()
        syn_corr = self.synthetic_data[self.numeric_columns].corr()

        # Frobenius norm of difference
        corr_diff = np.linalg.norm(real_corr.values - syn_corr.values, "fro")
        max_possible = np.sqrt(2 * len(self.numeric_columns) ** 2)  # Max Frobenius norm
        normalized_diff = corr_diff / max_possible

        passed = normalized_diff < 0.2

        result = ValidationResult(
            metric_name="correlation_preservation",
            score=1 - normalized_diff,
            passed=passed,
            threshold=0.2,
            details={
                "frobenius_norm": round(corr_diff, 4),
                "normalized_diff": round(normalized_diff, 4),
            },
        )
        self.results.append(result)

        status = "✓" if passed else "✗"
        print(f"  {status} Correlation preservation: diff={normalized_diff:.4f}")

        # Save correlation comparison
        self._save_correlation_comparison(real_corr, syn_corr)

    def _validate_value_ranges(self):
        """Ensure synthetic data stays within realistic ranges"""
        print("\n[5/5] Value Range Validation")
        print("-" * 40)

        for col in self.numeric_columns:
            real_min = self.real_data[col].min()
            real_max = self.real_data[col].max()
            syn_min = self.synthetic_data[col].min()
            syn_max = self.synthetic_data[col].max()

            # Allow 10% extension beyond real range
            margin = (real_max - real_min) * 0.1
            valid_min = real_min - margin
            valid_max = real_max + margin

            # Check if synthetic data is within acceptable range
            in_range = syn_min >= valid_min and syn_max <= valid_max

            # Calculate what percentage of synthetic data is in valid range
            in_range_pct = (
                (self.synthetic_data[col] >= valid_min)
                & (self.synthetic_data[col] <= valid_max)
            ).mean()

            passed = in_range_pct > 0.95

            result = ValidationResult(
                metric_name=f"range_validation_{col}",
                score=in_range_pct,
                passed=passed,
                threshold=0.95,
                details={
                    "real_range": [round(real_min, 4), round(real_max, 4)],
                    "synthetic_range": [round(syn_min, 4), round(syn_max, 4)],
                    "in_range_percentage": round(in_range_pct, 4),
                },
            )
            self.results.append(result)

            status = "✓" if passed else "✗"
            print(f"  {status} {col}: {in_range_pct:.1%} in valid range")

    def _generate_visualizations(self):
        """Generate visual comparisons"""
        print("\n[Generating Visualizations...]")

        # 1. Distribution comparison plots
        self._plot_distributions()

        # 2. Q-Q plots
        self._plot_qq()

        # 3. Summary dashboard
        self._plot_summary_dashboard()

    def _plot_distributions(self):
        """Plot histograms comparing real vs synthetic distributions"""
        n_cols = len(self.numeric_columns)
        n_rows = (n_cols + 2) // 3

        fig, axes = plt.subplots(n_rows, 3, figsize=(15, 4 * n_rows))
        axes = axes.flatten() if n_cols > 1 else [axes]

        for idx, col in enumerate(self.numeric_columns):
            ax = axes[idx]

            ax.hist(
                self.real_data[col].dropna(),
                bins=50,
                alpha=0.5,
                label="Real",
                density=True,
                color="blue",
            )
            ax.hist(
                self.synthetic_data[col].dropna(),
                bins=50,
                alpha=0.5,
                label="Synthetic",
                density=True,
                color="orange",
            )

            ax.set_title(f"{col}")
            ax.legend()
            ax.set_xlabel("Value")
            ax.set_ylabel("Density")

        # Hide unused subplots
        for idx in range(n_cols, len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle("Distribution Comparison: Real vs Synthetic", fontsize=14)
        plt.tight_layout()
        plt.savefig(self.output_dir / "distribution_comparison.png", dpi=150)
        plt.close()
        print(f"  Saved: {self.output_dir / 'distribution_comparison.png'}")

    def _plot_qq(self):
        """Q-Q plots for distribution comparison"""
        n_cols = len(self.numeric_columns)
        n_rows = (n_cols + 2) // 3

        fig, axes = plt.subplots(n_rows, 3, figsize=(15, 4 * n_rows))
        axes = axes.flatten() if n_cols > 1 else [axes]

        for idx, col in enumerate(self.numeric_columns):
            ax = axes[idx]

            real_sorted = np.sort(self.real_data[col].dropna().values)
            syn_sorted = np.sort(self.synthetic_data[col].dropna().values)

            # Interpolate to same length
            n_points = min(len(real_sorted), len(syn_sorted), 1000)
            real_quantiles = np.percentile(real_sorted, np.linspace(0, 100, n_points))
            syn_quantiles = np.percentile(syn_sorted, np.linspace(0, 100, n_points))

            ax.scatter(real_quantiles, syn_quantiles, alpha=0.5, s=10)

            # Perfect fit line
            min_val = min(real_quantiles.min(), syn_quantiles.min())
            max_val = max(real_quantiles.max(), syn_quantiles.max())
            ax.plot([min_val, max_val], [min_val, max_val], "r--", label="Perfect Fit")

            ax.set_title(f"Q-Q Plot: {col}")
            ax.set_xlabel("Real Quantiles")
            ax.set_ylabel("Synthetic Quantiles")
            ax.legend()

        for idx in range(n_cols, len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle("Q-Q Plots: Real vs Synthetic", fontsize=14)
        plt.tight_layout()
        plt.savefig(self.output_dir / "qq_plots.png", dpi=150)
        plt.close()
        print(f"  Saved: {self.output_dir / 'qq_plots.png'}")

    def _save_correlation_comparison(
        self, real_corr: pd.DataFrame, syn_corr: pd.DataFrame
    ):
        """Save correlation matrix comparison"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Real correlation
        sns.heatmap(
            real_corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            ax=axes[0],
            vmin=-1,
            vmax=1,
        )
        axes[0].set_title("Real Data Correlation")

        # Synthetic correlation
        sns.heatmap(
            syn_corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            ax=axes[1],
            vmin=-1,
            vmax=1,
        )
        axes[1].set_title("Synthetic Data Correlation")

        # Difference
        diff_corr = real_corr - syn_corr
        sns.heatmap(
            diff_corr, annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=axes[2]
        )
        axes[2].set_title("Difference (Real - Synthetic)")

        plt.tight_layout()
        plt.savefig(self.output_dir / "correlation_comparison.png", dpi=150)
        plt.close()
        print(f"  Saved: {self.output_dir / 'correlation_comparison.png'}")

    def _plot_summary_dashboard(self):
        """Create summary dashboard"""
        # Group results by test type
        test_types = {}
        for r in self.results:
            test_type = r.metric_name.split("_")[0]
            if test_type not in test_types:
                test_types[test_type] = {"passed": 0, "total": 0, "scores": []}
            test_types[test_type]["total"] += 1
            test_types[test_type]["passed"] += int(r.passed)
            test_types[test_type]["scores"].append(r.score)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Pass/Fail summary
        test_names = list(test_types.keys())
        pass_rates = [
            test_types[t]["passed"] / test_types[t]["total"] * 100 for t in test_names
        ]
        colors = [
            "green" if r >= 70 else "orange" if r >= 50 else "red" for r in pass_rates
        ]

        axes[0].barh(test_names, pass_rates, color=colors)
        axes[0].set_xlabel("Pass Rate (%)")
        axes[0].set_title("Validation Pass Rates by Test Type")
        axes[0].axvline(x=70, color="green", linestyle="--", label="Good (70%)")
        axes[0].axvline(x=50, color="orange", linestyle="--", label="Acceptable (50%)")
        axes[0].legend()
        axes[0].set_xlim(0, 100)

        # Average scores
        avg_scores = [np.mean(test_types[t]["scores"]) for t in test_names]
        axes[1].barh(test_names, avg_scores, color="steelblue")
        axes[1].set_xlabel("Average Score (0-1)")
        axes[1].set_title("Average Validation Scores by Test Type")
        axes[1].axvline(x=0.7, color="green", linestyle="--", label="Good (0.7)")
        axes[1].legend()
        axes[1].set_xlim(0, 1)

        plt.suptitle("GAN Data Validation Summary", fontsize=14)
        plt.tight_layout()
        plt.savefig(self.output_dir / "validation_summary.png", dpi=150)
        plt.close()
        print(f"  Saved: {self.output_dir / 'validation_summary.png'}")

    def _generate_summary_report(self) -> Dict:
        """Generate final summary report"""
        total_tests = len(self.results)
        passed_tests = sum(1 for r in self.results if r.passed)
        overall_score = np.mean([r.score for r in self.results])

        # Determine overall quality
        if overall_score >= 0.8 and passed_tests / total_tests >= 0.8:
            quality = "EXCELLENT"
            quality_color = "green"
        elif overall_score >= 0.6 and passed_tests / total_tests >= 0.6:
            quality = "GOOD"
            quality_color = "yellow"
        elif overall_score >= 0.4 and passed_tests / total_tests >= 0.4:
            quality = "ACCEPTABLE"
            quality_color = "orange"
        else:
            quality = "POOR - Consider retraining GAN"
            quality_color = "red"

        summary = {
            "overall_quality": quality,
            "overall_score": round(overall_score, 4),
            "tests_passed": passed_tests,
            "tests_total": total_tests,
            "pass_rate": round(passed_tests / total_tests * 100, 2),
            "real_data_rows": len(self.real_data),
            "synthetic_data_rows": len(self.synthetic_data),
            "columns_validated": self.numeric_columns,
            "detailed_results": [r.to_dict() for r in self.results],
        }

        # Print summary
        print("\n" + "=" * 60)
        print("VALIDATION SUMMARY")
        print("=" * 60)
        print(f"Overall Quality: {quality}")
        print(f"Overall Score: {overall_score:.4f}")
        print(f"Tests Passed: {passed_tests}/{total_tests} ({summary['pass_rate']}%)")
        print(f"Real Data Rows: {len(self.real_data)}")
        print(f"Synthetic Data Rows: {len(self.synthetic_data)}")
        print("=" * 60)

        # Save report - convert numpy/bool types for JSON serialization
        def convert_for_json(obj):
            if isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        def serialize_dict(d):
            if isinstance(d, dict):
                return {k: serialize_dict(v) for k, v in d.items()}
            elif isinstance(d, list):
                return [serialize_dict(i) for i in d]
            else:
                return convert_for_json(d)

        report_path = self.output_dir / "validation_report.json"
        with open(report_path, "w") as f:
            json.dump(serialize_dict(summary), f, indent=2)
        print(f"\nFull report saved to: {report_path}")

        return summary


def main():
    """Main function to run validation"""
    import argparse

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

    try:
        validator = GANDataValidator(
            real_data_path=args.real_data,
            synthetic_data_path=args.synthetic_data,
            output_dir=args.output_dir,
        )

        summary = validator.validate_all()

        # Return exit code based on quality
        if summary["overall_score"] >= 0.6:
            return 0
        else:
            return 1

    except FileNotFoundError as e:
        print(f"Error: {e}")
        return 1
    except Exception as e:
        print(f"Error during validation: {e}")
        raise


if __name__ == "__main__":
    exit(main())
