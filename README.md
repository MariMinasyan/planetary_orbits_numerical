# Planetary Orbits: Numerical Solution of Kepler's Equation

A numerical study of planetary motion using Kepler's equation. This project implements and compares several root-finding algorithms, investigates their convergence and efficiency, and applies them to visualize planetary orbits and verify Kepler's Second Law.

**Course:** CS 112 – Numerical Methods  
**Project:** Planetary Orbits

## Overview

Kepler's equation describes the relationship between time and the position of a planet moving around the Sun in an elliptical orbit:

<p align="center">
  <strong>E − e · sin(E) = M</strong>
</p>

where:

- **E** is the eccentric anomaly.
- **e** is the orbital eccentricity.
- **M** is the mean anomaly.

Since this equation generally cannot be solved analytically, numerical methods are used to approximate its solution.

The main goal of this project is to implement different numerical algorithms, compare their performance, and explore how numerical solutions can be used to model planetary motion.

## Numerical Methods

Four root-finding algorithms are implemented from scratch:

1. **Bisection Method** – A reliable method that repeatedly divides an interval into two halves to locate the root.
2. **Newton's Method** – Uses the function and its derivative to iteratively approach the root.
3. **Secant Method** – Approximates the derivative using two previous estimates.
4. **Hybrid Newton-Bisection Method** – Combines Newton's fast convergence with the reliability of bisection. If a Newton step leaves the current interval, a bisection step is used instead.

The algorithms are compared using:

- Number of iterations.
- Function evaluations.
- Numerical error.
- Convergence behavior.
- Reliability for different initial guesses.

## Experiments

The project contains several experiments.

### 1. Convergence Analysis

The numerical methods are tested using Mars' orbital eccentricity (**e = 0.093**) and mean anomaly (**M = 1**).

The experiment examines:

- Error reduction across iterations.
- Linear, quadratic, and superlinear convergence behavior.
- Empirical order of convergence.
- The relationship between accuracy and computational cost.

### 2. Mars Orbit Simulation

The hybrid method is used to calculate Mars' position at 360 equally spaced time intervals.

The orbital trajectory is reconstructed using:

<p align="center">
  <strong>x = a(cos(E) − e)</strong>
  <br><br>
  <strong>y = a√(1 − e²) · sin(E)</strong>
</p>

where:

- **a** is the semi-major axis.
- **e** is the orbital eccentricity.
- **E** is the eccentric anomaly.

The resulting orbit is used to investigate the relationship between time, orbital position, and distance from the Sun.

### 3. Kepler's Second Law

Kepler's Second Law states that a line connecting a planet to the Sun sweeps out equal areas in equal intervals of time.

The project calculates the swept areas between consecutive orbital positions and compares them with the theoretical value.

Both triangular approximations and more accurate sector-area calculations are examined.

### 4. Halley's Comet

The algorithms are also tested using Halley's Comet, which has a much higher orbital eccentricity (**e = 0.967**).

The experiment investigates:

- How eccentricity affects numerical convergence.
- The influence of different initial guesses.
- Cases where Newton's method struggles to converge.
- The reliability of the hybrid method across 1,000 mean anomaly values.

Additional stress tests examine the behavior of the algorithms for highly eccentric orbits and arbitrary initial guesses.

## Project Structure

```text
planetary_orbits_numerical/
│
├── kepler.py          # Numerical methods and orbital calculations
├── experiments.py     # Experiments, comparisons, and visualizations
├── figs/              # Generated plots
├── results.json       # Numerical experiment results
└── README.md
```

## Technologies

- **Python 3**
- **NumPy** – Numerical calculations and array operations.
- **Matplotlib** – Plotting and visualization.
- **SciPy** – Independent numerical validation using `brentq`.

The root-finding algorithms themselves are implemented from scratch. SciPy is used only as an independent reference for validating numerical results.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/MariMinasyan/planetary_orbits_numerical.git
```

### 2. Navigate to the project directory

```bash
cd planetary_orbits_numerical
```

### 3. Install the required libraries

```bash
pip install numpy matplotlib scipy
```

### 4. Run the experiments

```bash
python3 experiments.py
```

The script automatically:

- Executes the numerical experiments.
- Generates plots and saves them in the `figs/` directory.
- Saves numerical results in `results.json`.
- Prints the experiment results.

## Results and Visualizations

The experiments generate plots illustrating:

- Error versus iteration for different numerical methods.
- Empirical convergence orders.
- Mars' elliptical orbit.
- Orbital spacing at equally spaced time intervals.
- Swept areas and verification of Kepler's Second Law.
- Convergence behavior for Halley's Comet.
- Computational cost comparisons between numerical methods.

## Conclusion

This project demonstrates how numerical methods can be applied to a classical problem in celestial mechanics.

By implementing and comparing different root-finding algorithms, it highlights the importance of convergence rate, initial guesses, numerical stability, and reliability.

The experiments also demonstrate how numerical solutions of Kepler's equation can be used to reconstruct planetary orbits and investigate Kepler's laws of planetary motion.
