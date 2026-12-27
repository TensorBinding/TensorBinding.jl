using TensorBinding
using ITensors
using ITensorMPS
using LinearAlgebra
using Test

# The API functions tested below, imported by name (most are also exported; the export
# list is checked in test/exports.jl).
using TensorBinding: get_Hamiltonian, KPM_Tn, get_density_from_Tn,
                     mcweeny_purify, get_ldos, get_bands, winding_marker,
                     add_spin!, add_interaction!, get_scf

# The log tests ignore the deprecation warnings of the dependencies (Julia 1.14 and later).
include("own_logs.jl")

# TB_AUX_READS=throw: any read of the v0.2 auxiliary fields (H.spin_s, H.nambu_s, H.layer_s,
# H.sublattice_s) made by the package's own source throws, so that a run of the suite shows
# every internal read goes through the auxiliary register (core/Register.jl). Reads in the
# tests themselves are allowed. A runtime switch, not read at load time.
if get(ENV, "TB_AUX_READS", "") == "throw"
    TensorBinding._AUX_FIELD_READS[] = :throw_internal
    @info "TB_AUX_READS=throw: internal reads of the v0.2 auxiliary fields throw"
end

# TB_LAYOUT=binary|auto: the default layout of the builders for this run
# (TensorBinding._DEFAULT_LAYOUT; unset: the package default, :auto since 0.3). The layout
# tests below and the golden runners build their binary references at the binary default
# whatever it says. The package default is recorded first and checked below.
const PACKAGE_DEFAULT_LAYOUT = TensorBinding._DEFAULT_LAYOUT[]
if haskey(ENV, "TB_LAYOUT")
    let v = Symbol(ENV["TB_LAYOUT"])
        v in (:binary, :auto) || error("TB_LAYOUT must be binary or auto, got $(ENV["TB_LAYOUT"])")
        TensorBinding._DEFAULT_LAYOUT[] = v
        @info "TB_LAYOUT=$v: the default layout of the builders"
    end
end

# A file run at the binary default whatever TB_LAYOUT says: the layout tests, whose builds
# without a `layout` keyword are the binary references they compare the layouts with, and the
# regression tests written for the binary order (they read H.sites by position, pass
# `position = :pre`, test the 1D constructions on a 2D register or the 0.1 aliases, or pin
# exact log output). The layout tests check the same physics in the other layouts.
_binary_include(f) = TensorBinding._with_default_layout(() -> include(f), :binary)

@testset "TensorBinding.jl" begin

    # shared setup — built once, reused across testsets
    H = get_Hamiltonian("chain_1d", 1.0; L=4)
    Tn, _, _ = KPM_Tn(H, 80)

    @testset "Construction" begin
        @test H.L == 4
        @test H.N == 16
        @test H.mpo isa MPO
        @test length(H.sites) == 4

        H_ssh = get_Hamiltonian("ssh_sublattice", (t=1.0, d=0.5); L=3)
        @test H_ssh.N == 8
        @test length(H_ssh.sites) == 4   # 3 position qubits + 1 sublattice index
    end

    @testset "Hermiticity" begin
        for geom in ("chain_1d", "square_2d")
            Hg = get_Hamiltonian(geom, 1.0; L=4)
            Hadj = swapprime(dag(Hg.mpo), 0, 1)
            @test norm(Hg.mpo - Hadj) / norm(Hg.mpo) < 1e-10
        end
    end

    @testset "KPM — T₀ sum rule" begin
        # T_0(H̃) = identity, so tr(T_0) = N
        @test real(tr(Tn[1])) ≈ H.N atol=1e-6
    end

    @testset "Density matrix" begin
        ρ = get_density_from_Tn(Tn, 80; fermi=0.0, maxdim=40)
        @test real(tr(ρ)) ≈ H.N / 2 atol=0.5
    end

    @testset "Purification idempotency" begin
        ρ0 = get_density_from_Tn(Tn, 80; fermi=0.0, maxdim=40)
        ρ  = mcweeny_purify(ρ0; maxdim=60, tol=1e-4)
        ρ2 = apply(ρ, ρ; maxdim=60, cutoff=1e-8)
        @test norm(ρ2 - ρ) / norm(ρ) < 0.01
    end

    @testset "LDOS" begin
        ldos = get_ldos(H, 0.0)
        @test ldos isa MPS
        @test real(inner(ldos, ldos)) > 0
    end

    @testset "Band structure" begin
        ω_vals = range(-1.5, 1.5; length=5)
        Ak = get_bands(H, 80, 1, ω_vals; num_x=4)
        @test Ak isa Matrix
        @test size(Ak, 1) == 5
        @test size(Ak, 2) == 4
        @test all(≥(0), real.(Ak))
    end

    @testset "SSH winding number" begin
        L = 4
        H_top = get_Hamiltonian("ssh_sublattice", (t=1.0, d=-0.5); L=L)
        W_top = winding_marker(H_top; method=:kpm, Ncheb=100, maxdim=40, l=L, Lambda=10)
        @test real(W_top(H_top.N ÷ 2 + 1)) ≈ 1.0 atol=0.1

        H_triv = get_Hamiltonian("ssh_sublattice", (t=1.0, d=0.5); L=L)
        W_triv = winding_marker(H_triv; method=:kpm, Ncheb=100, maxdim=40, l=L, Lambda=10)
        @test real(W_triv(H_triv.N ÷ 2 + 1)) ≈ 0.0 atol=0.1
    end

    @testset "SCF magnetic Hubbard" begin
        # Explicit padded scale + McWeeny purification keep the density-matrix
        # solve numerically stable; maxiters=2 just checks the loop runs.
        H_scf = get_Hamiltonian("chain_1d", 1.0; L=4, scale=3.5)
        add_spin!(H_scf)
        add_interaction!(H_scf, 2.0)
        res = get_scf(H_scf, :magnetic;
                      density_method=:mcweeny,
                      scale=4.5,
                      maxiters=2,
                      purif_maxiter=20,
                      purif_tol=1e-4,
                      tol=1e-3,
                      mixing=0.25,
                      maxdim=40,
                      cutoff=1e-8,
                      verbose=false)
        @test res.H_up.mpo isa MPO
        @test res.H_dn.mpo isa MPO
    end

end

# The export list: defined, no clash with the dependencies, resolvable, in the docs.
include("exports.jl")

include("fibonacci.jl")
include("fibonacci_sampling.jl")

# The anti-mirror bit order of 2D registers (position_spaces/BitOrder.jl).
_binary_include("antimirror_layout.jl")
_binary_include("layout_register.jl")
_binary_include("layout_lattices.jl")
_binary_include("layout_mutators.jl")
_binary_include("layout_builders.jl")
_binary_include("layout_default.jl")
@testset "the builders' default layout is :auto (0.3)" begin
    @test PACKAGE_DEFAULT_LAYOUT === :auto
end
_binary_include("layout_spectral.jl")
_binary_include("layout_topology.jl")
_binary_include("layout_bare_helpers.jl")
_binary_include("layout_scf.jl")
_binary_include("layout_nh.jl")
_binary_include("layout_rpa.jl")
_binary_include("layout_gpu.jl")
include("metallic_mean.jl")
include("kbonacci.jl")
include("kpm_moment_columns.jl")
include("gpu_mps_ldos.jl")
include("krylov_minres.jl")
include("linsolve_residual.jl")
include("correction_vector.jl")
include("bugfix_cv_stall.jl")
include("bugfix_cv_seed.jl")
include("bugfix_cv_gpu.jl")
include("correction_vector_gpu.jl")      # GPU twins of the correction vectors (0.3)
include("rpa_column.jl")
include("sketch_products.jl")            # randomized compression of products (0.3.1)
include("sketch_memory.jl")              # a sketched pass within a memory budget (0.3.2)
include("sketch_solvers.jl")             # the solvers with product = :sketch (0.3.1)
include("product_defaults.jl")           # product = nothing: the default by family (0.3.1)

# Regression tests for the bugs found in the 2026-09 code audit
# (docs/dev/REORGANISATION_TODO.md, "Bugs").
_binary_include("bugfix_tbsystem.jl")
_binary_include("bugfix_rpa.jl")
_binary_include("bugfix_scfnh.jl")
include("bugfix_topology.jl")
include("bugfix_gpu.jl")
include("bugfix_pivots.jl")
include("bugfix_truncate.jl")
_binary_include("bugfix_rpamag.jl")
include("bugfix_haldanescale.jl")
_binary_include("bugfix_layeredlx.jl")
include("bugfix_tbsystem3.jl")
_binary_include("bugfix_rpacheb2d.jl")
include("bugfix_gpu3.jl")
include("bugfix_tdvp.jl")
include("bugfix_haldane_textbook.jl")
include("bugfix_density.jl")
include("bugfix_kpm4.jl")
include("bugfix_rpa4.jl")
include("bugfix_rpa5.jl")
include("bugfix_rpa6.jl")
_binary_include("bugfix_aux4.jl")
include("bugfix_scftopo4.jl")
_binary_include("bugfix_aux5.jl")
include("bugfix_exciton_nh4.jl")
_binary_include("bugfix_lattice4.jl")
include("bugfix_density_cache.jl")
include("bugfix_cache_safety.jl")
_binary_include("bugfix_soc_boundary.jl")
_binary_include("bugfix_linear_index_2d_warn.jl")
_binary_include("bugfix_bdg_hole_block.jl")
include("bugfix_build_K.jl")
_binary_include("bugfix_qtci_profiles.jl")
_binary_include("bugfix_large_L_cutoffs.jl")
include("bugfix_term_sum_elements.jl")      # the rule of the term sums (0.3)
_binary_include("bugfix_onsite_aux.jl")
include("bugfix_green_krylov_start.jl")
include("bugfix_green_krylov_size.jl")
include("bugfix_rpa_dyson_residual.jl")
include("bugfix_hsk_points.jl")             # the high-symmetry points (0.3)
include("bugfix_bands_momentum.jl")         # the momentum basis (0.3)
include("bugfix_scf_readouts.jl")           # the SCF readouts at large sizes (0.3)
include("bugfix_scf_loop_sums.jl")          # the SCF loops' sums and `product` at large sizes (0.3)
include("bugfix_tjunction_exact.jl")        # the T-junction lattice's exact shifts (0.3)
include("bugfix_kpm_shift.jl")              # the exact shift of the Chebyshev argument (0.3)
include("bugfix_kpm_product.jl")            # the true-metric KPM product, opt-in (0.3)
include("bugfix_purification_guess.jl")     # the exact initial guess of the purifications (0.3)
include("bugfix_mcweeny_stop.jl")           # McWeeny stops at its truncation floor (0.3)
include("bugfix_purification_product.jl")   # the opt-in product of the purifications (0.3)
include("bugfix_lean_product.jl")           # the lean zip-up of the purifications (0.3)
include("bugfix_marker_product.jl")         # the markers' projector takes `product` (0.3)
include("bugfix_marker_operator_warning.jl")  # the marker operator path warns (0.3)
include("bugfix_hermiticity_warning.jl")    # a non-Hermitian H warns at the purifications (0.3)
include("bugfix_marker_columns.jl")          # Chern marker, evaluation = :columns (0.3)
include("bugfix_layout_dense_warn_order.jl")   # the layout readers print no ITensors order warning (0.3)
include("bugfix_tdvp_expand.jl")             # Krylov-enlarged TDVP, expand_basis (0.3)
include("bugfix_thouless_pump_endpoint.jl")  # the pump reads U(k·dt) with P(k·dt) (0.3)
include("bugfix_valley_marker_normalisation.jl")  # the valley marker is doubled (0.3)
include("bugfix_shift_open_range.jl")        # an open shift by q >= 2^L is zero (0.3.1)
include("bugfix_green_krylov_sites.jl")      # get_green_krylov on non-qubit sites (0.3.1)
include("bugfix_haydock_cutoff.jl")          # the size-aware zip-up cutoff of haydock_cf (0.3.1)
include("bugfix_purification_precision.jl")  # a single-precision start warns (0.3.1)
include("bugfix_sketch_blind_warning.jl")    # a sketched purification cut on a deep register warns (0.3.1)
include("bugfix_ignored_keywords.jl")        # ignored keywords warn (0.3.1)
include("bugfix_marker_cell_area.jl")        # a zero cell area is an error (0.3.1)
include("bugfix_rms_error.jl")               # rms_error from the exact difference (0.3.1)
include("bugfix_scf_real_profiles.jl")       # the SCF loops' Hartree densities are real (0.3.1)
include("bugfix_sketch_default_limit.jl")     # the default sketch of the purifications: a memory limit (0.3.1)
include("bugfix_chain_complex_t.jl")          # chain_1d with a complex hop is Hermitian (0.3.2)
include("bugfix_complex_profiles.jl")         # complex on-site and pairing profiles (0.3.2)
include("bugfix_small_inputs.jl")             # one-bit QFT, a one-step pump (0.3.2)
include("bugfix_scf_layout_note.jl")          # no layout note from the SCF loops' copies (0.3.2)
include("bugfix_add_hopping_2d_boundary.jl")  # add_hopping! on a 2D H does not drop `boundary` (0.3.2)
include("bugfix_marker_aux_factors.jl")       # a marker of a spinful, Nambu or layered H is an error (0.3.2)
include("bugfix_marker_rectangular.jl")       # the Chern marker's default l is H.Lx (0.3.2)
include("bugfix_marker_brick.jl")             # the marker's area on the brick-wall honeycomb (0.3.2)
include("bugfix_gpu_marker_sp2.jl")           # SP2 on the GPU starts unshifted (0.3.2)
include("bugfix_sp2_maxiters.jl")             # SP2 short of its tolerance, open shells (0.3.2)
include("bugfix_fixed_cutoffs.jl")            # the Fock builder, the Haydock bubble, the NH block (0.3.2)
include("bugfix_bubble_cutoff.jl")            # get_bubble_mpo keeps the bond across the middle (0.3.2)
include("bugfix_staggered_start.jl")          # the staggered start with sublattice and layer factors (0.3.2)
include("bugfix_cdw_filling.jl")              # the default filling of scf_meanfield counts states (0.3.2)
include("bugfix_purification_band_edge.jl")   # McWeeny at a Fermi level near a band edge (0.3.2)

# The lattice builders as exact carry automata (src/lattice/automata.jl).
_binary_include("automata.jl")
_binary_include("bugfix_add_hopping_exact.jl")

# The 0.1 names and keywords renamed in 0.2: deprecated aliases with a one-time warning.
_binary_include("deprecations.jl")

# The keyword TBHamiltonian constructor (the positional overloads are gone).
include("tbhamiltonian_ctor.jl")

# The KPM scale maker: estimate_scale and the default get_Hamiltonian scales.
include("scale_maker.jl")

# Characterization tests: the sampling planners' current output, pinned before
# the code-organisation refactor (data in test/data/sampling_golden.jl).
include("sampling_golden.jl")

# Tier 1 characterization tests: every area's current output, pinned before the
# reorganisation (data in test/data/*_golden.jl, generators beside them). One parent
# testset, so that a mismatch in one area still lets the others run and report.
#
# They pin the outputs of the reference machine (Windows, Julia 1.12) at rtol 1e-10,
# which another BLAS, CPU or Julia version does not reproduce: rounding carried through
# truncated MPO arithmetic moves many outputs by 1e-9 to 1e-7, a few small-maxdim and
# DMRG cases by O(1), and `rand(rng, 1:N)` streams differ before Julia 1.11. They run
# by default, are skipped on CI (ENV["CI"] == "true"), and TB_GOLDEN=1 / TB_GOLDEN=0
# forces them on / off.
#
# The data were generated with one BLAS thread (see each generator's header), and the
# suites run with one too: threaded BLAS sums in another order, and the same
# amplification fails 11 golden tests on this machine at OpenBLAS's default 12 threads
# (the kagome RPA bubble moves by 6e-3, the Chern markers by 5e-8). Run a golden file on
# its own with OPENBLAS_NUM_THREADS=1 for the same reason.
const RUN_GOLDEN = get(ENV, "TB_GOLDEN", get(ENV, "CI", "false") == "true" ? "0" : "1") == "1"
if RUN_GOLDEN
    blas_threads = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        @testset "Characterization (golden)" begin
            include("golden_kpm.jl")
            include("golden_rpa.jl")
            include("golden_qft.jl")
            include("golden_nh.jl")
            include("golden_lattice.jl")
            include("golden_scftopo.jl")
            include("golden_gpu.jl")
            include("golden_dynamics.jl")
        end
    finally
        BLAS.set_num_threads(blas_threads)
    end
else
    @info "Characterization (golden) suites skipped: CI, or TB_GOLDEN=0 (set TB_GOLDEN=1 to run them)"
end
