import json
from pprint import pprint

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from typing import Dict, Tuple, Optional
import warnings


class LogTransformErrorModeler:
    """
    Model error distributions using log-transformation to achieve normality
    This allows using just mean and std to capture the full distribution
    """

    def __init__(self, error_samples: np.ndarray, min_positive_offset: float = 1e-10,name: str = ""):
        """
        Initialize with error samples

        Args:
            error_samples: Array of error measurements
            min_positive_offset: Small value to add to handle zero/negative errors
        """
        self.original_errors = np.array(error_samples)
        self.min_positive_offset = min_positive_offset
        self.transform_params = {}
        self.log_stats = {}
        self.dist_name = name

    def analyze_log_transformation(self, transformations=['log', 'log1p', 'shifted_log']) -> Dict:
        """
        Test different log transformations to find the best one for normality

        Args:
            transformations: List of transformation types to try

        Returns:
            Dictionary with results for each transformation
        """
        results = {}

        for transform_type in transformations:
            try:
                # Apply transformation
                transformed_data = self._apply_transformation(self.original_errors, transform_type)

                # Test normality
                normality_results = self._test_normality(transformed_data)

                # Store results
                results[transform_type] = {
                    'transformed_data': transformed_data,
                    'mean': np.mean(transformed_data),
                    'std': np.std(transformed_data),
                    'normality_tests': normality_results,
                    'transformation_valid': not np.any(np.isnan(transformed_data))
                }

            except Exception as e:
                results[transform_type] = {
                    'error': str(e),
                    'transformation_valid': False
                }

        # Find best transformation
        best_transform = self._select_best_transformation(results)

        if best_transform:
            self.transform_params = {
                'type': best_transform,
                'mean': results[best_transform]['mean'],
                'std': results[best_transform]['std']
            }
            self.log_stats = results[best_transform]

        return results

    def _apply_transformation(self, data: np.ndarray, transform_type: str) -> np.ndarray:
        """Apply specified log transformation"""

        if transform_type == 'log':
            # Standard log transformation - requires positive data
            if np.any(data <= 0):
                # Add small offset to handle zeros/negatives
                data_shifted = data + self.min_positive_offset
                self.transform_params['offset'] = self.min_positive_offset
            else:
                data_shifted = data
                self.transform_params['offset'] = 0
            return np.log(data_shifted)

        elif transform_type == 'log1p':
            # log(1 + x) transformation - handles zeros naturally
            return np.log1p(data)

        elif transform_type == 'shifted_log':
            # log(x + c) where c is chosen to optimize normality
            if np.any(data <= 0):
                min_val = np.min(data)
                shift = abs(min_val) + self.min_positive_offset
            else:
                shift = np.min(data) / 10  # Small shift even for positive data

            self.transform_params['shift'] = shift
            return np.log(data + shift)

        else:
            raise ValueError(f"Unknown transformation type: {transform_type}")

    def _test_normality(self, data: np.ndarray) -> Dict:
        """Test normality of transformed data using multiple tests"""

        # Remove any infinite or NaN values
        clean_data = data[np.isfinite(data)]

        if len(clean_data) < 8:  # Minimum for normality tests
            return {'insufficient_data': True}

        results = {}

        # Shapiro-Wilk test (most powerful for small samples)
        try:
            if len(clean_data) <= 5000:  # Shapiro-Wilk limitation
                stat, p_value = stats.shapiro(clean_data)
                results['shapiro_wilk'] = {'statistic': stat, 'p_value': p_value}
        except:
            pass

        # Anderson-Darling test
        try:
            ad_result = stats.anderson(clean_data, dist='norm')
            results['anderson_darling'] = {
                'statistic': ad_result.statistic,
                'critical_values': ad_result.critical_values,
                'significance_levels': ad_result.significance_levels
            }
        except:
            pass

        # Kolmogorov-Smirnov test
        try:
            # Fit normal distribution to data
            mu, sigma = stats.norm.fit(clean_data)
            ks_stat, ks_p = stats.kstest(clean_data, lambda x: stats.norm.cdf(x, mu, sigma))
            results['kolmogorov_smirnov'] = {'statistic': ks_stat, 'p_value': ks_p}
        except:
            pass

        # D'Agostino's normality test
        try:
            if len(clean_data) >= 20:  # Minimum for D'Agostino test
                dag_stat, dag_p = stats.normaltest(clean_data)
                results['dagostino'] = {'statistic': dag_stat, 'p_value': dag_p}
        except:
            pass

        # Calculate skewness and kurtosis
        results['skewness'] = stats.skew(clean_data)
        results['kurtosis'] = stats.kurtosis(clean_data)

        return results

    def _select_best_transformation(self, results: Dict) -> Optional[str]:
        """Select the transformation that achieves best normality"""

        valid_transforms = {k: v for k, v in results.items()
                            if v.get('transformation_valid', False)}

        if not valid_transforms:
            return None

        # Score each transformation based on normality tests
        scores = {}

        for transform_name, data in valid_transforms.items():
            score = 0
            normality = data['normality_tests']

            # Shapiro-Wilk test (higher p-value is better)
            if 'shapiro_wilk' in normality:
                score += normality['shapiro_wilk']['p_value'] * 0.4

            # Kolmogorov-Smirnov test (higher p-value is better)
            if 'kolmogorov_smirnov' in normality:
                score += normality['kolmogorov_smirnov']['p_value'] * 0.3

            # D'Agostino test (higher p-value is better)
            if 'dagostino' in normality:
                score += normality['dagostino']['p_value'] * 0.2

            # Penalize high skewness and kurtosis
            skew_penalty = max(0, abs(normality['skewness']) - 0.5) * 0.05
            kurt_penalty = max(0, abs(normality['kurtosis']) - 0.5) * 0.05
            score -= (skew_penalty + kurt_penalty)

            scores[transform_name] = score

        # Return transformation with highest score
        return max(scores.items(), key=lambda x: x[1])[0]

    def create_log_normal_generator(self) -> callable:
        """
        Create error generator using log-normal approach

        Returns:
            Function that generates errors by sampling from normal distribution
            in log space and transforming back
        """
        if not self.transform_params:
            raise ValueError("Must run analyze_log_transformation() first")

        transform_type = self.transform_params['type']
        log_mean = self.transform_params['mean']
        log_std = self.transform_params['std']

        def error_generator(size=1):
            # Sample from normal distribution in log space
            log_samples = np.random.normal(log_mean, log_std, size)

            # Transform back to original space
            if transform_type == 'log':
                offset = self.transform_params.get('offset', 0)
                return np.exp(log_samples) - offset

            elif transform_type == 'log1p':
                return np.expm1(log_samples)  # exp(x) - 1

            elif transform_type == 'shifted_log':
                shift = self.transform_params['shift']
                return np.exp(log_samples) - shift

            else:
                raise ValueError(f"Unknown transform type: {transform_type}")

        # Add metadata to generator
        error_generator.log_mean = log_mean
        error_generator.log_std = log_std
        error_generator.transform_type = transform_type
        error_generator.original_mean = np.mean(self.original_errors)
        error_generator.original_std = np.std(self.original_errors)

        return error_generator

    def validate_generator(self, generator: callable, n_samples: int = 10000) -> Dict:
        """
        Validate the log-normal generator against original data

        Args:
            generator: Error generator function
            n_samples: Number of samples for validation

        Returns:
            Dictionary with validation metrics
        """
        # Generate samples
        generated_samples = generator(n_samples)

        # Compare statistics
        validation = {
            'original_stats': {
                'mean': np.mean(self.original_errors),
                'std': np.std(self.original_errors),
                'min': np.min(self.original_errors),
                'max': np.max(self.original_errors),
                'median': np.median(self.original_errors),
                'skewness': stats.skew(self.original_errors),
                'kurtosis': stats.kurtosis(self.original_errors)
            },
            'generated_stats': {
                'mean': np.mean(generated_samples),
                'std': np.std(generated_samples),
                'min': np.min(generated_samples),
                'max': np.max(generated_samples),
                'median': np.median(generated_samples),
                'skewness': stats.skew(generated_samples),
                'kurtosis': stats.kurtosis(generated_samples)
            }
        }

        # Calculate relative errors
        validation['relative_errors'] = {}
        for stat in ['mean', 'std', 'median']:
            orig = validation['original_stats'][stat]
            gen = validation['generated_stats'][stat]
            if orig != 0:
                validation['relative_errors'][stat] = abs(gen - orig) / abs(orig)

        # Two-sample KS test to compare distributions
        try:
            ks_stat, ks_p = stats.ks_2samp(self.original_errors, generated_samples)
            validation['ks_test'] = {'statistic': ks_stat, 'p_value': ks_p}
        except:
            validation['ks_test'] = {'error': 'Could not perform KS test'}

        return validation

    def print_analysis_summary(self, transformation_results: Dict) -> None:
        """Print formatted summary of log transformation analysis"""

        print("=" * 80)
        print("LOG-TRANSFORMATION ERROR MODELING ANALYSIS")
        print("=" * 80)

        # Original data statistics
        print(f"\nORIGINAL ERROR STATISTICS:")
        print(f"  Sample Size:    {len(self.original_errors):,}")
        print(f"  Mean:          {np.mean(self.original_errors):.6e}")
        print(f"  Std:           {np.std(self.original_errors):.6e}")
        print(f"  Range:         [{np.min(self.original_errors):.6e}, {np.max(self.original_errors):.6e}]")
        print(f"  Skewness:      {stats.skew(self.original_errors):.4f}")
        print(f"  Kurtosis:      {stats.kurtosis(self.original_errors):.4f}")

        # Transformation results
        print(f"\nTRANSFORMATION ANALYSIS:")
        print(f"{'Transform':<15} {'Valid':<8} {'Log Mean':<12} {'Log Std':<12} {'Normality Score'}")
        print("-" * 70)

        for transform_name, result in transformation_results.items():
            if result.get('transformation_valid', False):
                mean_val = result['mean']
                std_val = result['std']

                # Calculate simple normality score
                normality = result['normality_tests']
                score = 0
                if 'shapiro_wilk' in normality:
                    score += normality['shapiro_wilk']['p_value'] * 0.5
                if 'kolmogorov_smirnov' in normality:
                    score += normality['kolmogorov_smirnov']['p_value'] * 0.5

                print(f"{transform_name:<15} {'✓':<8} {mean_val:<12.4f} {std_val:<12.4f} {score:.4f}")
            else:
                print(f"{transform_name:<15} {'✗':<8} {'N/A':<12} {'N/A':<12} {'N/A'}")

        # Best transformation details
        if self.transform_params:
            best_transform = self.transform_params['type']
            print(f"\n🏆 BEST TRANSFORMATION: {best_transform.upper()}")
            print(f"   Log-space mean: {self.transform_params['mean']:.6f}")
            print(f"   Log-space std:  {self.transform_params['std']:.6f}")

            # Show normality test results for best transformation
            best_normality = transformation_results[best_transform]['normality_tests']
            print(f"\n   NORMALITY TESTS:")

            if 'shapiro_wilk' in best_normality:
                sw = best_normality['shapiro_wilk']
                status = "✓ Normal" if sw['p_value'] > 0.05 else "✗ Not normal"
                print(f"     Shapiro-Wilk:    p = {sw['p_value']:.4f} ({status})")

            if 'kolmogorov_smirnov' in best_normality:
                ks = best_normality['kolmogorov_smirnov']
                status = "✓ Normal" if ks['p_value'] > 0.05 else "✗ Not normal"
                print(f"     Kolmogorov-Smirnov: p = {ks['p_value']:.4f} ({status})")

            print(f"     Skewness:        {best_normality['skewness']:.4f}")
            print(f"     Kurtosis:        {best_normality['kurtosis']:.4f}")
        else:
            print(f"\n❌ NO SUITABLE TRANSFORMATION FOUND")

    def print_validation_results(self, validation: Dict) -> None:
        """Print validation results comparing generated vs original errors"""

        print(f"\n{'=' * 60}")
        print("GENERATOR VALIDATION RESULTS")
        print(f"{'=' * 60}")

        print(f"{'Statistic':<12} {'Original':<15} {'Generated':<15} {'Rel. Error':<12} {'Status'}")
        print("-" * 70)

        stats_to_check = ['mean', 'std', 'median']
        for stat in stats_to_check:
            orig = validation['original_stats'][stat]
            gen = validation['generated_stats'][stat]
            rel_err = validation['relative_errors'].get(stat, float('inf'))

            if rel_err < 0.05:
                status = "✓ Excellent"
            elif rel_err < 0.1:
                status = "~ Good"
            elif rel_err < 0.2:
                status = "⚠ Acceptable"
            else:
                status = "✗ Poor"

            print(f"{stat.capitalize():<12} {orig:<15.6e} {gen:<15.6e} {rel_err:<12.3f} {status}")

        # KS test results
        if 'ks_test' in validation and 'p_value' in validation['ks_test']:
            ks_p = validation['ks_test']['p_value']
            ks_status = "✓ Same distribution" if ks_p > 0.05 else "✗ Different distributions"
            print(f"\nTwo-sample KS test: p = {ks_p:.4f} ({ks_status})")

    def plot_transformation_comparison(self, transformation_results: Dict, figsize=(15, 10)):
        """
        Plot original vs transformed distributions to visualize normality
        """
        import matplotlib.pyplot as plt

        valid_transforms = {k: v for k, v in transformation_results.items()
                            if v.get('transformation_valid', False)}

        n_transforms = len(valid_transforms)
        if n_transforms == 0:
            print("No valid transformations to plot")
            return

        fig, axes = plt.subplots(2, n_transforms + 1, figsize=figsize)
        if n_transforms == 0:
            axes = axes.reshape(2, -1)

        # Plot original distribution
        axes[0, 0].hist(self.original_errors, bins=50, alpha=0.7, density=True, color='blue')
        axes[0, 0].set_title('Original Errors\n(Raw Data)')
        axes[0, 0].set_ylabel('Density')

        # Q-Q plot for original data
        stats.probplot(self.original_errors, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot: Original vs Normal')
        axes[1, 0].grid(True)

        # Plot transformed distributions
        for i, (transform_name, result) in enumerate(valid_transforms.items(), 1):
            transformed_data = result['transformed_data']

            # Histogram of transformed data with normal overlay
            axes[0, i].hist(transformed_data, bins=50, alpha=0.7, density=True, color='orange')

            # Overlay normal distribution
            mu, sigma = result['mean'], result['std']
            x = np.linspace(transformed_data.min(), transformed_data.max(), 100)
            normal_curve = stats.norm.pdf(x, mu, sigma)
            axes[0, i].plot(x, normal_curve, 'r-', linewidth=2, label='Normal fit')
            axes[0, i].set_title(f'{transform_name.replace("_", " ").title()}\nLog-space Distribution')
            axes[0, i].legend()

            # Q-Q plot for transformed data
            stats.probplot(transformed_data, dist="norm", plot=axes[1, i])
            axes[1, i].set_title(f'Q-Q Plot: {transform_name}')
            axes[1, i].grid(True)

        plt.tight_layout()
        plt.savefig("transformation_comparison_"+self.dist_name+".png", dpi=300)


def compare_log_vs_empirical(error_samples: np.ndarray, n_test_samples: int = 10000) -> Dict:
    """
    Compare log-transform approach vs empirical sampling

    Args:
        error_samples: Original error measurements
        n_test_samples: Number of samples for comparison

    Returns:
        Dictionary comparing both approaches
    """
    # Log-transform approach
    log_modeler = LogTransformErrorModeler(error_samples)
    transform_results = log_modeler.analyze_log_transformation()

    if log_modeler.transform_params:
        log_generator = log_modeler.create_log_normal_generator()
        log_validation = log_modeler.validate_generator(log_generator, n_test_samples)
        log_samples = log_generator(n_test_samples)
    else:
        log_generator = None
        log_validation = None
        log_samples = None

    # Empirical sampling approach
    def empirical_generator(size=1):
        return np.random.choice(error_samples, size=size, replace=True)

    empirical_samples = empirical_generator(n_test_samples)

    # Compare approaches
    comparison = {
        'log_transform': {
            'available': log_generator is not None,
            'validation': log_validation,
            'samples': log_samples,
            'parameters': log_modeler.transform_params if log_modeler.transform_params else None
        },
        'empirical': {
            'available': True,
            'samples': empirical_samples,
            'original_size': len(error_samples)
        }
    }

    # Statistical comparison
    if log_samples is not None:
        # Compare the two generated datasets
        try:
            ks_stat, ks_p = stats.ks_2samp(log_samples, empirical_samples)
            comparison['methods_comparison'] = {
                'ks_statistic': ks_stat,
                'ks_p_value': ks_p,
                'similar_distributions': ks_p > 0.05
            }
        except:
            comparison['methods_comparison'] = {'error': 'Could not compare'}

    return comparison





def main():

    implementations = ["summary_float.json"] #"summary_fix.txt","summary_exp.txt",
    for impl in implementations:
        with (open(impl, 'rb') as f):
            error_data = json.load(f)
        for operation in error_data:
            modeler = LogTransformErrorModeler(error_data[operation]['mae'], name=operation)
            transform_results = modeler.analyze_log_transformation()

            # Print analysis
            modeler.print_analysis_summary(transform_results)

            # Plot comparison
            modeler.plot_transformation_comparison(transform_results)



if __name__ == "__main__":
    main()