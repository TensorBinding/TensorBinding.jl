```@meta
CurrentModule = TensorBinding
```

# GPU

GPU-accelerated mirrors of the CPU solvers, powered by CUDA.jl. Most entry points accept a `type` (alias `dtype`) keyword (`ComplexF32`, `ComplexF64`, `Float32`, `Float64`). Real types are valid only for real Hamiltonians and real-space outputs; `get_bands_gpu` (quantics Fourier transform), the non-Hermitian and time-evolution entry points, and `chern_marker_gpu` require a complex type. The correction-vector entry points (`get_correction_vector_gpu`, `get_ldos_cv_gpu`, `get_exciton_ldos_cv_gpu`, `refine_bound_state_gpu`) have no `type` keyword: they solve in ComplexF64.

```@autodocs
Modules = [TensorBinding]
Pages   = ["gpu/device.jl", "gpu/primitives.jl", "gpu/kpm.jl", "gpu/bands.jl",
           "gpu/topology.jl", "gpu/purification.jl", "gpu/scf.jl", "gpu/exciton.jl",
           "gpu/nh.jl", "gpu/timeev.jl", "gpu/conductivity.jl",
           "gpu/correction_vector.jl"]
```
