# gpu/correction_vector.jl — the correction vectors (ω + iη − H)⁻¹|b⟩ on the GPU: one
# frequency, the site and exciton LDOS scans, the refinement of an isolated level.
#
# Thin wrappers (0.3): the operator, the probe and the start are put on the device in
# ComplexF64, and the CPU solvers of solvers/CorrectionVector.jl run unchanged on the device
# tensors: ITensorMPS.linsolve with KrylovKit's GMRES or the package's MINRES, the Krylov
# seed, the residual check with its exact-sum fallback (_linsolve_residual, whose norm
# estimate builds its state on the operator's device since 0.3.0) and its zip-up estimate
# above the size bound (_linsolve_residual_product). `x` comes back to the
# CPU, and the device memory is released before the twin returns.
#
# ComplexF64 only, so there is no `type` keyword (an ArgumentError names it): the rounding
# of the solve grows as ‖H‖/η, which correction vectors are there to make small, and the
# residual check cannot certify a single-precision solve: its rounding floor,
# √(32·eps)·(|ω| + ‖H‖)·‖x‖/‖b‖ (_linsolve_residual), is 2e-3·(|ω| + ‖H‖)·‖x‖/‖b‖ in
# Float32, of the order of the default rtol = 0.02 for a vector of norm one. Inputs
# already on the device in another element type are cast to ComplexF64 there, which keeps
# their values.
#
# Entry points: get_correction_vector_gpu, get_ldos_cv_gpu, get_exciton_ldos_cv_gpu,
#   refine_bound_state_gpu
# Depends on: solvers/CorrectionVector.jl (get_correction_vector, refine_bound_state,
#   _cv_mpo, _ldos_cv, _exciton_ldos_cv, _cv_ldos_scalar), gpu/device.jl (_check_gpu,
#   _ensure_gpu, _to_gpu, _to_cpu_mps, _gpu_gc!).


# The keyword checks of the twins, before anything is uploaded, so that the messages name
# the twin: no `type`/`dtype`, a positive `eta`, a known `solver`.
function _cv_gpu_check(caller::String, kwargs)
    for k in (:type, :dtype)
        haskey(kwargs, k) && throw(ArgumentError(
            "$caller: there is no `$k` keyword: the correction vectors are solved in ComplexF64"))
    end
    haskey(kwargs, :eta) && !(kwargs[:eta] > 0) &&
        throw(ArgumentError("$caller: eta must be positive, got $(kwargs[:eta])"))
    haskey(kwargs, :solver) && !(kwargs[:solver] in (:gmres, :minres)) &&
        throw(ArgumentError("$caller: solver must be :gmres or :minres, got :$(kwargs[:solver])"))
    return nothing
end

# An MPO or MPS already on the device, in ComplexF64: returned as it is when every tensor
# is, otherwise each tensor multiplied by one(ComplexF64) on the device (values kept).
function _cv_device_c64(x::Union{MPO,MPS})
    all(j -> eltype(x[j]) === ComplexF64, eachindex(x)) && return x
    ts = [one(ComplexF64) * x[j] for j in eachindex(x)]
    return x isa MPO ? MPO(ts) : MPS(ts)
end

# The operator, probe and start of a one-probe twin on the device in ComplexF64: uploaded
# when on the CPU, cast on the device when there in another type (a mix of CPU and GPU
# tensors in one MPS or MPO is an error).
function _cv_gpu_inputs(H, b::MPS, x0, caller::String)
    _check_gpu(caller)
    up(ψ) = _cv_device_c64(_ensure_gpu(ψ, ComplexF64; caller))
    return up(_cv_mpo(H)), up(b), x0 === nothing ? nothing : up(x0)
end

_cv_x_to_host(r) = merge(r, (; x = _to_cpu_mps(r.x)))

"""
    get_correction_vector_gpu(H, b::MPS, ω; <get_correction_vector keywords>)
        -> (; G, x, residual, residual_floor, converged, maxlinkdim, sweeps, rounds,
              residual_method)

`get_correction_vector` on a GPU: the same arguments, keywords and result, with `x` on
the CPU (ComplexF64). `H` (a `TBHamiltonian` or an MPO), `b` and `x0` are uploaded in
ComplexF64. Inputs already on the device are used there, cast to ComplexF64 when they
are in another element type: the values of a 32-bit operator are kept, so the result is
the solution for that rounded operator. Needs CUDA.jl.

The solve is in double precision only, and a `type` or `dtype` keyword is an
`ArgumentError`: the rounding of the solve grows as ‖H‖/η, and the residual check
cannot certify a single-precision solve.

Above 2^27 numbers per array (2 GiB in ComplexF64), a bound set for host memory, the
residual is estimated from zip-up products, as on the CPU, which run on the device and
hold about that many numbers at a time. On a card with little memory, a large `x` can run
out of device memory in the check instead.
"""
function get_correction_vector_gpu(H::Union{TBHamiltonian,MPO}, b::MPS, ω::Real;
                                   x0::Union{MPS,Nothing} = nothing, kwargs...)
    caller = "get_correction_vector_gpu"
    _cv_gpu_check(caller, kwargs)
    Hg, bg, x0g = _cv_gpu_inputs(H, b, x0, caller)
    try
        return _cv_x_to_host(get_correction_vector(Hg, bg, ω; x0 = x0g, kwargs...))
    finally
        Hg = bg = x0g = nothing
        _gpu_gc!()
    end
end

"""
    get_ldos_cv_gpu(H::TBHamiltonian, X::Int, ω_vals; eta=1e-2,
                    <projection keywords>, <get_correction_vector keywords>)
        -> (; ldos, G, residual, converged, maxlinkdims)
    get_ldos_cv_gpu(H::TBHamiltonian, X::Int, ω::Real; …)
        -> (; ldos, G, residual, converged, maxlinkdim)

`get_ldos_cv` on a GPU: the same scan (warm starts, one scan per auxiliary sector), the
same keywords and result. The operator and each probe are uploaded in ComplexF64, and
the device memory is released after each sector. No `type` keyword (see
`get_correction_vector_gpu`). Needs CUDA.jl.
"""
function get_ldos_cv_gpu(H::TBHamiltonian, X::Int, ω_vals; kwargs...)
    caller = "get_ldos_cv_gpu"
    _check_gpu(caller)
    _cv_gpu_check(caller, kwargs)
    try
        return _ldos_cv(H, X, ω_vals, caller, _to_gpu, _gpu_gc!; kwargs...)
    finally
        _gpu_gc!()
    end
end

get_ldos_cv_gpu(H::TBHamiltonian, X::Int, ω::Real; kwargs...) =
    _cv_ldos_scalar(get_ldos_cv_gpu(H, X, [ω]; kwargs...))

"""
    get_exciton_ldos_cv_gpu(H::TBHamiltonian, X::Int, ω_vals; eta=1e-2,
                            <get_correction_vector keywords>)
        -> (; ldos, G, residual, converged, maxlinkdims)
    get_exciton_ldos_cv_gpu(H::TBHamiltonian, X::Int, ω::Real; …)
        -> (; ldos, G, residual, converged, maxlinkdim)

`get_exciton_ldos_cv` on a GPU: the contact probe |X, X⟩ of an exciton Hamiltonian, the
same scan, keywords and result. No `type` keyword (see `get_correction_vector_gpu`).
Needs CUDA.jl.
"""
function get_exciton_ldos_cv_gpu(H::TBHamiltonian, X::Int, ω_vals; kwargs...)
    caller = "get_exciton_ldos_cv_gpu"
    _check_gpu(caller)
    _cv_gpu_check(caller, kwargs)
    try
        return _exciton_ldos_cv(H, X, ω_vals, caller, _to_gpu, _gpu_gc!; kwargs...)
    finally
        _gpu_gc!()
    end
end

get_exciton_ldos_cv_gpu(H::TBHamiltonian, X::Int, ω::Real; kwargs...) =
    _cv_ldos_scalar(get_exciton_ldos_cv_gpu(H, X, [ω]; kwargs...))

"""
    refine_bound_state_gpu(H, b::MPS, ω0; eta_steps=(0.05, 0.01, 1e-3, 1e-4), x0=nothing,
                           <get_correction_vector keywords>)
        -> (; energy, weight, x, residual, energy_step, converged, history)

`refine_bound_state` on a GPU: the same iteration, keywords and result, with `x` on the
CPU (ComplexF64). `H`, `b` and `x0` are put on the device in ComplexF64 as by
`get_correction_vector_gpu`. Needs CUDA.jl.
"""
function refine_bound_state_gpu(H::Union{TBHamiltonian,MPO}, b::MPS, ω0::Real;
                                x0::Union{MPS,Nothing} = nothing, kwargs...)
    caller = "refine_bound_state_gpu"
    haskey(kwargs, :eta) && throw(ArgumentError(
        "$caller: `eta` is not a keyword here; the broadenings are eta_steps"))
    haskey(kwargs, :eta_steps) && isempty(kwargs[:eta_steps]) &&
        throw(ArgumentError("$caller: eta_steps is empty"))
    _cv_gpu_check(caller, kwargs)
    Hg, bg, x0g = _cv_gpu_inputs(H, b, x0, caller)
    try
        return _cv_x_to_host(refine_bound_state(Hg, bg, ω0; x0 = x0g, kwargs...))
    finally
        Hg = bg = x0g = nothing
        _gpu_gc!()
    end
end
