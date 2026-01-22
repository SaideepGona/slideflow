#!/usr/bin/env python3
"""
Simulation to calculate the probability of having at least one pair of identical
binary vectors after random bit flips.

Parameters:
- vector_length: Length of each binary vector (default: 1000)
- num_vectors: Number of vectors to generate
- num_flips: Number of features that have a 50% chance of flipping
- num_simulations: Number of Monte Carlo simulations to run

The simulation:
1. Generates random binary vectors
2. For each vector, randomly selects `num_flips` positions
3. Each selected position has a 50% chance of flipping (0->1 or 1->0)
4. Checks if any two vectors are identical after the flips
5. Estimates probability by running many simulations
"""

import numpy as np
from collections import defaultdict
import argparse
from typing import Tuple
import matplotlib.pyplot as plt


def generate_vectors(num_vectors: int, vector_length: int) -> np.ndarray:
    """Generate random binary vectors."""
    return np.random.randint(0, 2, size=(num_vectors, vector_length), dtype=np.uint8)


def apply_flips(vectors: np.ndarray, num_flips: int) -> np.ndarray:
    """
    Apply random flips to each vector.

    For each vector, randomly select `num_flips` positions.
    Each selected position has a 50% chance of flipping.
    """
    num_vectors, vector_length = vectors.shape
    result = vectors.copy()

    for i in range(num_vectors):
        # Select random positions to potentially flip
        flip_positions = np.random.choice(vector_length, size=num_flips, replace=False)
        # Each position has 50% chance of actually flipping
        flip_mask = np.random.random(num_flips) < 0.5
        positions_to_flip = flip_positions[flip_mask]
        # Apply flips (XOR with 1)
        result[i, positions_to_flip] ^= 1

    return result


def has_collision(vectors: np.ndarray) -> bool:
    """Check if any two vectors are identical."""
    num_vectors = vectors.shape[0]

    # Convert vectors to tuples for hashing
    seen = set()
    for i in range(num_vectors):
        vec_tuple = vectors[i].tobytes()
        if vec_tuple in seen:
            return True
        seen.add(vec_tuple)

    return False


def run_simulation(
    num_vectors: int,
    vector_length: int,
    num_flips: int,
    num_simulations: int,
    verbose: bool = True
) -> float:
    """
    Run Monte Carlo simulation to estimate collision probability.

    Returns the estimated probability of at least one collision.
    """
    collisions = 0

    for sim in range(num_simulations):
        # Generate random vectors
        vectors = generate_vectors(num_vectors, vector_length)

        # Apply random flips
        flipped_vectors = apply_flips(vectors, num_flips)

        # Check for collisions
        if has_collision(flipped_vectors):
            collisions += 1

        if verbose and (sim + 1) % 1000 == 0:
            current_prob = collisions / (sim + 1)
            print(f"  Simulation {sim + 1}/{num_simulations}: "
                  f"current collision probability = {current_prob:.6f}")

    return collisions / num_simulations


def theoretical_approximation(num_vectors: int, vector_length: int, num_flips: int) -> float:
    """
    Provide a theoretical approximation for the collision probability.

    This uses the birthday problem approximation:
    P(collision) ≈ 1 - exp(-n^2 / (2 * N))

    Where n is the number of vectors and N is the effective number of
    possible distinct vectors after flipping.

    After flipping, each vector can be in one of 2^vector_length states,
    but the effective diversity depends on the number of flips.
    """
    # The number of possible states is 2^vector_length
    # But we approximate using birthday problem formula
    n = num_vectors
    # Effective state space: 2^vector_length possible binary vectors
    N = 2 ** vector_length

    # Birthday problem approximation
    exponent = -(n * (n - 1)) / (2 * N)
    prob_no_collision = np.exp(exponent)

    return 1 - prob_no_collision


def run_parameter_sweep(
    vector_length: int = 1000,
    num_simulations: int = 10000,
    num_vectors_range: list = None,
    num_flips_range: list = None
) -> dict:
    """
    Run simulations across a range of parameters.

    Returns a dictionary with results for each parameter combination.
    """
    if num_vectors_range is None:
        num_vectors_range = [10, 50, 100, 500, 1000]
    if num_flips_range is None:
        num_flips_range = [1, 5, 10, 50, 100]

    results = {}

    for num_vectors in num_vectors_range:
        for num_flips in num_flips_range:
            if num_flips > vector_length:
                continue

            print(f"\nRunning: {num_vectors} vectors, {num_flips} flips, "
                  f"{vector_length} vector length")

            prob = run_simulation(
                num_vectors=num_vectors,
                vector_length=vector_length,
                num_flips=num_flips,
                num_simulations=num_simulations,
                verbose=False
            )

            results[(num_vectors, num_flips)] = prob
            print(f"  Collision probability: {prob:.6f}")

    return results


def plot_results(results: dict, vector_length: int, save_path: str = None):
    """Plot the simulation results as a heatmap."""
    # Extract unique values
    num_vectors_vals = sorted(set(k[0] for k in results.keys()))
    num_flips_vals = sorted(set(k[1] for k in results.keys()))

    # Create matrix
    matrix = np.zeros((len(num_vectors_vals), len(num_flips_vals)))
    for i, nv in enumerate(num_vectors_vals):
        for j, nf in enumerate(num_flips_vals):
            if (nv, nf) in results:
                matrix[i, j] = results[(nv, nf)]

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')

    ax.set_xticks(range(len(num_flips_vals)))
    ax.set_xticklabels(num_flips_vals)
    ax.set_yticks(range(len(num_vectors_vals)))
    ax.set_yticklabels(num_vectors_vals)

    ax.set_xlabel('Number of Flips (50% chance each)')
    ax.set_ylabel('Number of Vectors')
    ax.set_title(f'Collision Probability\n(Vector Length = {vector_length})')

    # Add colorbar
    cbar = plt.colorbar(im)
    cbar.set_label('Probability of Collision')

    # Add text annotations
    for i in range(len(num_vectors_vals)):
        for j in range(len(num_flips_vals)):
            text = ax.text(j, i, f'{matrix[i, j]:.3f}',
                          ha='center', va='center', color='black', fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"\nPlot saved to {save_path}")
    else:
        plt.show()


def run_vector_count_analysis(
    vector_length: int = 1000,
    num_flips: int = 10,
    num_simulations: int = 1000,
    max_vectors: int = 10000
) -> Tuple[int, list]:
    """
    Find the approximate number of vectors needed for 50% collision probability.

    Uses binary search to efficiently find the threshold.
    """
    print(f"\nSearching for 50% collision threshold...")
    print(f"Vector length: {vector_length}, Flips: {num_flips}")

    # Track results for plotting
    results = []

    # For very large vector spaces, use theoretical approximation first
    # Birthday problem: n ≈ sqrt(2 * N * ln(2)) for 50% probability
    # where N = 2^vector_length
    theoretical_50 = np.sqrt(2 * (2 ** vector_length) * np.log(2))
    print(f"Theoretical 50% threshold (birthday): ~{theoretical_50:.2e} vectors")

    # Test a range of vector counts
    test_points = [10, 100, 1000, 10000, 100000]
    test_points = [p for p in test_points if p <= max_vectors]

    for num_vectors in test_points:
        prob = run_simulation(
            num_vectors=num_vectors,
            vector_length=vector_length,
            num_flips=num_flips,
            num_simulations=num_simulations,
            verbose=False
        )
        results.append((num_vectors, prob))
        print(f"  {num_vectors} vectors: {prob:.4f} collision probability")

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Simulate binary vector collision probability after random flips'
    )
    parser.add_argument('--num-vectors', '-n', type=int, default=100,
                        help='Number of binary vectors (default: 100)')
    parser.add_argument('--vector-length', '-l', type=int, default=1000,
                        help='Length of each binary vector (default: 1000)')
    parser.add_argument('--num-flips', '-f', type=int, default=10,
                        help='Number of positions with 50%% flip chance (default: 10)')
    parser.add_argument('--num-simulations', '-s', type=int, default=10000,
                        help='Number of Monte Carlo simulations (default: 10000)')
    parser.add_argument('--sweep', action='store_true',
                        help='Run parameter sweep instead of single simulation')
    parser.add_argument('--demo', action='store_true',
                        help='Run demonstration with smaller vectors where collisions occur')
    parser.add_argument('--plot', type=str, default=None,
                        help='Save plot to specified path (only with --sweep)')

    args = parser.parse_args()

    print("=" * 60)
    print("Binary Vector Collision Simulation")
    print("=" * 60)

    if args.demo:
        # Demonstration with smaller vector sizes where collisions actually occur
        print("\n*** DEMONSTRATION MODE ***")
        print("Using smaller vector lengths where collisions become observable\n")

        demo_configs = [
            (20, 100, 5),    # 20-bit vectors, 100 vectors, 5 flips
            (20, 500, 5),    # 20-bit vectors, 500 vectors, 5 flips
            (20, 1000, 5),   # 20-bit vectors, 1000 vectors, 5 flips
            (30, 10000, 10), # 30-bit vectors, 10000 vectors, 10 flips
            (40, 10000, 10), # 40-bit vectors, 10000 vectors, 10 flips
        ]

        print(f"{'Vec Len':<10} {'Num Vecs':<12} {'Flips':<8} {'Collision Prob':<15} {'Theoretical':<15}")
        print("-" * 60)

        for vec_len, num_vecs, num_flips in demo_configs:
            prob = run_simulation(
                num_vectors=num_vecs,
                vector_length=vec_len,
                num_flips=num_flips,
                num_simulations=args.num_simulations,
                verbose=False
            )
            theoretical = theoretical_approximation(num_vecs, vec_len, num_flips)
            print(f"{vec_len:<10} {num_vecs:<12} {num_flips:<8} {prob:<15.6f} {theoretical:<15.6f}")

        print("\n" + "=" * 60)
        print("Key Insight for 1000-length vectors:")
        print("=" * 60)
        print("With 1000-bit vectors, the state space is 2^1000 ≈ 10^301")
        print("This is astronomically larger than the number of atoms in the")
        print("observable universe (~10^80).")
        print("\nUsing the birthday problem formula:")
        print("  For 50% collision chance: need ~sqrt(2 * 2^1000 * ln(2))")
        print("  ≈ 10^150 vectors")
        print("\nWith only millions or billions of vectors, collision probability")
        print("is effectively 0 for 1000-bit vectors.")

    elif args.sweep:
        print(f"\nRunning parameter sweep with {args.num_simulations} simulations each")
        print(f"Vector length: {args.vector_length}")

        results = run_parameter_sweep(
            vector_length=args.vector_length,
            num_simulations=args.num_simulations
        )

        if args.plot:
            plot_results(results, args.vector_length, args.plot)

        print("\n" + "=" * 60)
        print("Summary of Results")
        print("=" * 60)
        print(f"{'Vectors':<10} {'Flips':<10} {'Collision Prob':<15}")
        print("-" * 35)
        for (nv, nf), prob in sorted(results.items()):
            print(f"{nv:<10} {nf:<10} {prob:<15.6f}")

    else:
        print(f"\nParameters:")
        print(f"  Number of vectors: {args.num_vectors}")
        print(f"  Vector length: {args.vector_length}")
        print(f"  Number of flip positions: {args.num_flips}")
        print(f"  Number of simulations: {args.num_simulations}")

        # Theoretical approximation
        theoretical = theoretical_approximation(
            args.num_vectors, args.vector_length, args.num_flips
        )
        print(f"\nTheoretical approximation (birthday problem): {theoretical:.10f}")

        print(f"\nRunning {args.num_simulations} simulations...")
        probability = run_simulation(
            num_vectors=args.num_vectors,
            vector_length=args.vector_length,
            num_flips=args.num_flips,
            num_simulations=args.num_simulations
        )

        print("\n" + "=" * 60)
        print("Results")
        print("=" * 60)
        print(f"Estimated collision probability: {probability:.6f}")
        print(f"  ({probability * 100:.4f}%)")
        print(f"\nThis means: out of {args.num_simulations} trials, approximately")
        print(f"  {int(probability * args.num_simulations)} had at least one pair of identical vectors")


if __name__ == '__main__':
    main()
