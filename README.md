<img src="TensorBinding_logo.png" width="50%">

**TensorBinding.jl**  
*Compressing Condensed Matter Problems with Tensor Networks*

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://TensorBinding.github.io/TensorBinding.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://TensorBinding.github.io/TensorBinding.jl/dev/)
[![Build Status](https://github.com/TensorBinding/TensorBinding.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/TensorBinding/TensorBinding.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/TensorBinding/TensorBinding.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/TensorBinding/TensorBinding.jl)

**TensorBinding.jl** is a Julia package for constructing and studying tight-binding Hamiltonians as **Matrix Product Operators (MPOs)** in the *quantics binary* (QTT) representation. Ordinarily, *N = 2<sup>L</sup>* sites are encoded in *L* qubit sites; projected position spaces can embed a different physical site count in the same register. This keeps bond dimensions small (typically ≤ 10) for physically relevant models. Arbitrary hopping matrices are compressed automatically via **Quantics Tensor Cross Interpolation (QTCI)**.

---

### Installation

```julia
using Pkg
Pkg.add("TensorBinding")
```

Dependencies are resolved automatically: [ITensors.jl](https://github.com/ITensor/ITensors.jl) (with NDTensors), [ITensorMPS.jl](https://github.com/ITensor/ITensorMPS.jl), [QuanticsTCI.jl](https://github.com/tensor4all/QuanticsTCI.jl) (with Quantics.jl, QuanticsGrids.jl and TensorCrossInterpolation.jl), and [FFTW.jl](https://github.com/JuliaMath/FFTW.jl). [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) is optional and is not installed with the package — no GPU required for CPU workflows. To enable the `*_gpu` functions, add it to your own environment (`Pkg.add("CUDA")`) and run `using CUDA` at any point before the first GPU call (before or after `using TensorBinding`); without it, those calls stop with an error explaining how to load it.

---

### Quick Start

See the [`examples/`](examples/) folder for notebooks covering the main workflows.

---

### Key Features

**Hamiltonian construction**
- 1D: nearest-neighbour chain, SSH (uniform and sublattice-explicit), uniform with on-site potential
- 1D quasicrystals: Aubry–André–Harper, and Fibonacci, metallic-mean and k-bonacci chains in projected position spaces
- 2D: square, triangular, honeycomb, kagomé, Lieb, and dice lattices — including sublattice-explicit models with an explicit unit-cell index; the lattices are built exactly, as carry automata, with every bond kept at any size unless `tol` or `maxdim` is given
- Generic *n*th-nearest-neighbour hopping on any 2D geometry (`add_hopping_2D!`): uniform, direction-dependent, site-dependent, or fully position+direction-dependent amplitude functions; open boundaries, or a torus in the anti-mirror layout
- Arbitrary hopping matrix `f(i,j)` compressed via QTCI (`hopping2MPO`)

**Site layouts**
- The builders pick the site order that keeps projectors and functions of *H* at small bond dimension (`layout = :auto`): the chain layout in 1D, the anti-mirror layout in 2D (the *y* bits coarse to fine, the auxiliary factors at the centre, the *x* bits fine to coarse); `layout = :binary` gives the order of 0.2
- `to_layout` converts Hamiltonians, operators and states between layouts; `layout_matrix`, `layout_state`, `layout_element`, `layout_diagonal` and friends read and write in cell labels, the same in every layout
- See the Site Layouts page of the documentation, with notes for upgrading from 0.2

**Geometry & auxiliary DOF extensions**
- Real-space geometry functions for all lattices; geometric centroid helpers
- Spin-½ and Nambu factors (`add_spin!`, `add_superconductivity!`), with layer and sublattice factors, in an auxiliary register placed by the layout (`has_aux`, `aux_operator`, `aux_block`, `aux_trace`, …)
- Zeeman coupling, Ising SOC, Rashba SOC; singlet *s*-wave, *p*-wave (Kitaev), and arbitrary custom pairing (`type=:custom`)

**Kernel Polynomial Method (KPM)**
- Chebyshev expansion of spectral functions, LDOS, Green's functions, and density matrices
- Kernels: Jackson (default), Lorentz, Fejér, Dirichlet, HODC
- Three complementary modes: MPO (full operator), diagonal/online (memory-efficient LDOS), MPS (reference-state propagation)
- Exact trace DOS from an online three-MPO recursion, including projected position spaces
- Band structure *A(k,ω)* via QFT conjugation (`get_bands`), per axis at the true *(k<sub>x</sub>, k<sub>y</sub>)* in the anti-mirror layout; supports spin, BdG, layer, and sublattice projections (`spin_proj`, `nambu_proj`, `layer_proj`, `sublat_proj`, switched on automatically for a `TBHamiltonian`)
- Density matrix purification: McWeeny (quadratic convergence) and SP2 (electron-number controlled)
- MPO products truncated in the true metric, at a cutoff that scales with the system (`product` keyword), so that single matrix elements of large systems survive

**Topological invariants**
- Real-space Chern marker (2D) and winding-number density (1D) via KPM or purification; the Chern marker also from the columns of the projector, with no MPO × MPO product (`evaluation = :columns`)
- Quenched and flat position operators; compatible with all lattice geometries and auxiliary DOFs

**Green's functions and response**
- Krylov Green's functions as MPOs (`get_green_krylov`), with GMRES or MINRES as the local solver and a residual check
- Correction vectors for one row of the resolvent (`get_correction_vector`, `get_ldos_cv`, `get_exciton_ldos_cv`, `refine_bound_state`), on CPU and GPU
- RPA: the polarization bubble by KPM or Krylov (`get_bubble_mpo`), charge and magnetic susceptibilities from the Dyson equation (`get_rpa_susceptibility`), one column of *χ* (`get_rpa_susceptibility_column`), and the Wynn-accelerated series (`get_rpa_susceptibility_wynn`)

**Non-Hermitian systems**
- Hermitization into a 2×2 block form with a placeable auxiliary index (`:pre`/`:post`)
- Four KPM spectral algorithms on a complex energy grid (`nh_spectrum_grid`):
  - `:scalar` — MPO×MPO partial recursion, total DOS
  - `:diag` — same recursion + site-resolved diagonal LDOS MPS
  - `:mps` — dual-chain MPS at a single probe site, O(χ_H·χ_ψ)
  - `:stochastic` — Monte Carlo trace with random product-state probes, no MPO×MPO products
- Complex on-site potentials, spatially modulated loss/gain, and non-reciprocal skin-effect hopping

**Real-time evolution**
- Pure states: TDVP (time-independent and time-dependent *H*), with an optional Krylov basis expansion (`expand_basis`) for low-rank starts; compressed propagator MPO via QTCI
- Density matrices (Hermitian): RK4 integration of *dρ/dt = −i[H(t), ρ]*
- Density matrices (non-Hermitian): RK4 integration of *dρ/dt = −i(Hρ − ρH†)*

**Many-body: SCF & exciton**
- Self-consistent mean-field (Hubbard): Hartree/CDW, magnetic, and BdG pairing channels
- Electron–hole Hamiltonian on an interleaved 2*L*-site quantics chain; contact interaction; MPS probes in real and momentum space

**GPU acceleration**
- CUDA-accelerated counterparts for KPM, band structure, topology, SCF, two-particle LDOS, and correction vectors
- Setup (Hamiltonian construction, k-path bookkeeping) stays on CPU; Chebyshev recurrence and MPO products offloaded to GPU
