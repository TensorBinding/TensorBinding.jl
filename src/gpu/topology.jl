# gpu/topology.jl — the GPU real-space Chern marker chern_marker_gpu, the GPU mirror of
# chern_marker (physics/Topology.jl): a thin wrapper that runs the CPU kernels on GPU MPOs,
# the McWeeny/SP2 loops (_mcweeny_iterate, _sp2_iterate) and the marker assembly
# (_chern_marker), with the GPU truncations as keywords. One entry point, so the
# file has no sections. Moved from the former gpu/GPU_tk.jl.
#
# Main entry point: chern_marker_gpu (get_C_gpu up to v0.1.1).
# Depends on: core/TBSystem.jl, solvers/DMRG.jl (_ensure_scale!), physics/Topology.jl
# (_chern_marker, _get_projector), physics/Purification.jl
# (purification_initial_guess, _mcweeny_iterate, _sp2_iterate, _half_filling),
# gpu/device.jl.

"""
    chern_marker_gpu(H::TBHamiltonian, xfunc=nothing, yfunc=nothing;
                     method=:mcweeny, fermi=0.0, l=nothing, Lambda=10,
                     Ncheb=300, maxdim=500, cutoff=1e-8,
                     Nel=nothing, quenched=true, dtype=ComplexF32,
                     printinfo=false, product=:zipup) -> Function

GPU-accelerated real-space Chern marker.  Mirrors `chern_marker` but runs all
MPO×MPO products (projector assembly and C1–C4 construction) on GPU.

Returns the same closure `C_at(uc::Int) -> ComplexF64` as `chern_marker`.

# Key differences from `chern_marker`
- All `apply`/`truncate!` operations run on GPU tensors.
- `dtype` (default `ComplexF32`) selects the GPU element type; the marker is
  intrinsically complex, so only `ComplexF32` / `ComplexF64` are accepted. Use
  `dtype=ComplexF64` to avoid NaN from ComplexF32 eigendecompositions on large
  systems at tight cutoffs (a warning is emitted for `ComplexF32` + `cutoff < 1e-6`).
- For `method=:mcweeny` and `method=:sp2`, only the initial guess
  (`purification_initial_guess`) is built on CPU; it is moved to GPU and the
  purification loop runs there. For `method=:kpm` the whole projector is built
  on CPU (via `_get_projector`), then moved to GPU.
- `chern_marker`'s `sequential` and `evaluation` keywords are not accepted; the quenched
  marker is always assembled from the C1–C4 MPOs, the operator path, which `cutoff` and
  `maxdim` do not control (see **Accuracy** in `get_C_op_MPO_from_P`; it warns once per
  session). For local markers use the CPU `chern_marker(…; evaluation = :columns)` (or
  `sequential = true`), or `get_C_op_MPO_from_P(…; evaluation = :columns)` on a projector
  moved to the host.
- The default `method` is `:mcweeny` (`chern_marker` defaults to `:kpm`), and
  `printinfo` prints progress.
- `product` (0.3) is the MPO × MPO product of the McWeeny and SP2 loops: `:zipup` (default,
  the 0.2 loop) or `:lean`, the same loop with the zip-up assembled slice by slice
  (`_lean_product`: the same products to rounding, without the d²χ³ intermediate once it
  exceeds the slice budget). The marker assembly keeps the zip-up, at bonds of the same
  size, and can still run out of memory where the purification no longer does.

All other keyword arguments are identical to `chern_marker` (up to v0.1.1 this function
was `get_C_gpu`).
"""
function chern_marker_gpu(H::TBHamiltonian, xfunc=nothing, yfunc=nothing;
                   method::Symbol   = :mcweeny,
                   fermi::Real      = 0.0,
                   l                = nothing,
                   Lambda::Union{Nothing,Real} = nothing,
                   Ncheb::Union{Nothing,Int}   = nothing,
                   maxdim::Int      = 500,
                   cutoff::Real     = 1e-8,
                   Nel              = nothing,
                   quenched::Bool   = true,
                   dtype::Type{<:Complex} = ComplexF32,
                   printinfo::Bool  = false,
                   product::Symbol  = :zipup)
    _check_gpu_purification_product(product, "chern_marker_gpu")

    Λ_val = Float64(something(Lambda, 10))
    Ncheb = something(Ncheb, 300)
    l     = something(l, H.Lx, H.L ÷ 2)      # as chern_marker (0.3.2)
    # in the anti-mirror layout the position operators and probes of chern_marker (layout_H)
    _in_layout(H) || _require_binary_position_space(H, "chern_marker_gpu")
    _in_layout(H) && (has_aux(H, :spin) || has_aux(H, :nambu) || has_aux(H, :layer)) &&
        throw(ArgumentError("chern_marker_gpu takes a sublattice factor at most"))
    _check_gpu("chern_marker_gpu")
    gpu_type = _resolve_gpu_type("chern_marker_gpu", dtype, nothing, cutoff)

    # ── geometry ──────────────────────────────────────────────────────────────
    if xfunc === nothing || yfunc === nothing
        geom = H.geometry_uc !== nothing ? H.geometry_uc :
               H.geometry   !== nothing ? H.geometry   :
               error("chern_marker_gpu: H has no geometry; provide xfunc and yfunc explicitly.")
        xfunc === nothing && (xfunc = (i, _) -> geom(i + 1)[1])
        yfunc === nothing && (yfunc = (i, _) -> geom(i + 1)[2])
    end

    # ── projector: build initial guess on CPU, purify on GPU ──────────────────
    printinfo && _gpu_log("Building initial projector guess (CPU)..."; indent=0)
    _ensure_scale!(H)
    # SP2 fixes the filling through Nel and needs a start in [0, 1]: the unshifted guess, as
    # sp2_purify(H) (0.3.2; the guess at `fermi` leaves [0, 1], and SP2 could stop on it)
    P0_cpu = purification_initial_guess(H; ϵF=(method == :sp2 ? 0.0 : fermi), maxdim=maxdim,
                                        cutoff=cutoff)
    P = _to_gpu(P0_cpu, gpu_type)

    # The CPU McWeeny/SP2 loops (physics/Purification.jl) on GPU MPOs, with the GPU
    # truncations: each square and update truncated with `cutoff` only, the SP2
    # expansion 2P − P² summed with `cutoff` and `maxdim`; GPU memory is freed after
    # every iteration.
    if method == :mcweeny
        printinfo && _gpu_log("McWeeny purification on GPU..."; indent=0)
        P = _mcweeny_iterate(P; maxiters=30, maxdim, cutoff=Float64(cutoff), tol=1e-5,
                             trunc=(:cutoff,), after_step=_gpu_gc!, product,
                             progress = printinfo ? function (iter, err, ρ)
                                 iter % 5 == 0 &&
                                     println("  McWeeny iter $iter: err=$err  maxlinkdim=$(maxlinkdim(ρ))")
                             end : nothing)
        H._density_cache = nothing   # don't cache GPU MPO in CPU field
    elseif method == :sp2
        Nel_val = Nel === nothing ? _half_filling(H) : Int(Nel)
        printinfo && _gpu_log("SP2 purification on GPU (Nel=$Nel_val)..."; indent=0)
        P = _sp2_iterate(P, Nel_val; maxiters=40, maxdim, cutoff=Float64(cutoff), tol=1e-5,
                         trunc=(:cutoff,), add_trunc=(:cutoff, :maxdim), after_step=_gpu_gc!,
                         product,
                         progress = printinfo ? function (iter, err, ρ)
                             println("  SP2 iter $iter: err=$err  maxlinkdim=$(maxlinkdim(ρ))")
                         end : nothing)
    elseif method == :kpm
        # KPM: use CPU projector, just move to GPU
        P_cpu = _get_projector(H; method=:kpm, fermi=fermi, Ncheb=Ncheb,
                               maxdim=maxdim, cutoff=cutoff)
        P = _to_gpu(P_cpu, gpu_type)
    else
        error("chern_marker_gpu: unknown method :$method. Choose :mcweeny, :sp2, or :kpm")
    end
    printinfo && _gpu_log("Projector ready, maxlinkdim=$(maxlinkdim(P))"; indent=0)

    # ── the CPU marker assembly on GPU MPOs ──────────────────────────────────
    # Q = I − P summed with `maxdim` and `cutoff`, then truncated with `cutoff`, as
    # are C1–C4 and the flat operator; operators and basis states uploaded with
    # gpu_type; GPU memory freed after each step.
    progress = printinfo ? function (stage, M)
        stage === :positions && _gpu_log("Position operators on GPU."; indent=0)
        stage === :products  && _gpu_log("8 intermediate MPO products done."; indent=0)
        stage in (:C1, :C2, :C3) && _gpu_log("$stage done, maxlinkdim=$(maxlinkdim(M))"; indent=0)
        stage === :C4        && _gpu_log("C4 done. Closure ready."; indent=0)
        return nothing
    end : nothing
    return _chern_marker(P, H.L, H.sites, xfunc, yfunc;
                         l, Λ=Λ_val, maxdim, cutoff=Float64(cutoff), quenched,
                         to_device=_to_gpu, device_type=gpu_type,
                         q_add=(:cutoff, :maxdim), q_trunc=(:cutoff,),
                         c_trunc=(:cutoff,), flat_trunc=(:cutoff,),
                         progress, after_step=_gpu_gc!,
                         layout_H = _in_layout(H) ? H : nothing)
end
