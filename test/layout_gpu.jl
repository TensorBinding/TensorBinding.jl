# The GPU twins in the anti-mirror layout (layout plan, phase A3): get_ldos_spatial_gpu,
# get_dos_stochastic_gpu, get_bands_gpu, chern_marker_gpu, scf_magnetic_hubbard_gpu with
# get_scf_magnetization_gpu, and the stochastic NH DOS, each against a reference already
# checked against the binary order (the CPU layout path, or the GPU binary path where the
# GPU purification settings differ from the CPU ones). ComplexF64 on the device, tight
# cutoffs. Skipped without a functional CUDA.jl.
module LayoutGPUTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra, Random
const TB = TensorBinding
using TensorBinding: get_Hamiltonian, add_zeeman!, add_onsite!, add_nh_onsite!

@testset "GPU twins in the anti-mirror layout" begin
    cuda_functional = false
    if Base.find_package("CUDA") !== nothing
        try
            @eval using CUDA
            cuda_functional = CUDA.functional()
        catch
        end
    end
    if !cuda_functional
        @test_skip "CUDA.jl not functional"
    else
        ω = [-1.3, -0.2, 0.6]
        Hb = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2)
        add_zeeman!(Hb, 0.3; direction = :x)                     # spin × sublattice, fused
        Hb.scale, Hb.center = 5.0, 0.0
        Hl = TB.to_layout(Hb, :auto)
        g = (; type = ComplexF64, cutoff = 1e-14, maxdim = 600)

        @testset "get_ldos_spatial_gpu" begin
            want = TB.get_ldos_spatial(Hl, 12, ω; mode = :mpo, cutoff = 1e-14, maxdim = 600)
            @test TB.get_ldos_spatial_gpu(Hl, 12, ω; g...) ≈ want atol = 1e-9
            want = TB.get_ldos_spatial(Hl, 12, ω; mode = :mpo, proj_s = 1, cutoff = 1e-14, maxdim = 600)
            @test TB.get_ldos_spatial_gpu(Hl, 12, ω; proj_s = 1, g...) ≈ want atol = 1e-9
            # the block readout: the coarse blocks by the label bits of the layout's sites
            want = TB.get_ldos_spatial(Hb, 12, ω; mode = :mpo, reduce = :block, num_x = 2,
                                       num_y = 2, cutoff = 1e-14, maxdim = 600)
            @test TB.get_ldos_spatial_gpu(Hl, 12, ω; reduce = :block, num_x = 2, num_y = 2, g...) ≈
                  want atol = 1e-9
        end

        @testset "get_dos_stochastic_gpu (same probes)" begin
            want = TB.get_dos_stochastic(Hl, 12, ω; N_sample = 4, spin_proj = true,
                                         cutoff = 1e-14, maxdim = 600)
            @test TB.get_dos_stochastic_gpu(Hl, 12, ω; N_sample = 4, spin_proj = true, g...) ≈ want atol = 1e-9
        end

        @testset "get_bands_gpu: true 2D momenta" begin
            Lx, Ly = 3, 2
            Hs = get_Hamiltonian("square_2d", 1.0; L = Lx + Ly, Lx, layout = :auto)
            Sx = TB.axis_shift_mpo(Hs, 1, 0; boundary = :torus)
            Sy = TB.axis_shift_mpo(Hs, 0, 1; boundary = :torus)
            adj = TB.shift_adjoint_mpo
            W = foldl((a, b) -> +(a, b; cutoff = 1e-14),
                      [1.0 * Sx, 1.0 * adj(Sx), 0.35 * Sy, 0.35 * adj(Sy)])
            H = TB.TBHamiltonian(Hs; mpo = TB.aux_embed(W, Hs))
            add_zeeman!(H, 0.4; direction = :z)
            H.scale, H.center = 3.0, 0.0
            ωb = collect(range(-2.5, 2.5; length = 9))
            kg = [[k] for k in (0, 1, 3, 9, 26)]
            want = TB.get_bands(H, 30, 2, ωb; k_groups_override = kg, maxdim = 200,
                                cutoff = 1e-14, tol = 1e-14)
            got = TB.get_bands_gpu(H, 30, ωb; k_groups_override = kg, type = ComplexF64,
                                   maxdim = 200, cutoff = 1e-14, tol = 1e-14)
            @test got ≈ want atol = 1e-9
        end

        @testset "chern_marker_gpu" begin
            Cb = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2)
            add_onsite!(Cb, 0.1; sublat = 1); add_onsite!(Cb, -0.1; sublat = 2)
            TB.add_hopping_2D!(Cb, (dx, dy, fs, ts) -> 0.25im *
                get(Dict((1, 0, 1, 1) => 1, (0, 1, 1, 1) => -1, (1, -1, 1, 1) => -1,
                         (1, 0, 2, 2) => -1, (0, 1, 2, 2) => 1, (1, -1, 2, 2) => 1),
                    (dx, dy, fs, ts), 0); Lx = 2, Ly = 2, nn = 2, tol = 1e-14)
            Cb.scale, Cb.center = 4.0, 0.0
            Cl = TB.to_layout(Cb, :auto)
            kw = (; dtype = ComplexF64, maxdim = 400, cutoff = 1e-12)
            mb = TB.chern_marker_gpu(Cb; kw...)
            ml = TB.chern_marker_gpu(Cl; kw...)
            for uc in (1, 6, 16)
                @test ml(uc) ≈ mb(uc) atol = 1e-4       # the GPU McWeeny stops at 1e-5
            end
        end

        @testset "scf_magnetic_hubbard_gpu and its magnetization" begin
            Sb = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2)
            add_onsite!(Sb, n -> 0.15 * sin(1.3n)); TB.add_spin!(Sb)
            Sl = TB.to_layout(Sb, :auto)
            kw = (; scale = 6.0, max_scf_iter = 3, scf_tol = 1e-12, maxdim = 400,
                  cutoff = 1e-12, purif_tol = 1e-10, purif_maxiter = 80, verbose = false,
                  type = ComplexF64)
            rb = TB.scf_magnetic_hubbard_gpu(Sb, 2.5; kw...)
            rl = TB.scf_magnetic_hubbard_gpu(Sl, 2.5; kw...)
            prof(H, ψ) = TB._label_vector(ψ, getfield(H, :aux), TB._position_bits(H))
            @test prof(rl.H_up, rl.rho_up) ≈ prof(rb.H_up, rb.rho_up) atol = 1e-5
            mb = TB.get_scf_magnetization_gpu(rb; x_groups = [[1], [6], [11]])
            ml = TB.get_scf_magnetization_gpu(rl; x_groups = [[1], [6], [11]])
            @test ml.values ≈ mb.values atol = 1e-5
            # block sampling, by the label bits in the layout
            mb = TB.get_scf_magnetization_gpu(rb; reduce = :block, num_x = 2, num_y = 2)
            ml = TB.get_scf_magnetization_gpu(rl; reduce = :block, num_x = 2, num_y = 2)
            @test ml.values ≈ mb.values atol = 1e-5
        end

        @testset "stochastic NH DOS (same probes)" begin
            Nb = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2)
            add_nh_onsite!(Nb, n -> 0.3im * (-1)^n; tol = 1e-14)
            Nl = TB.to_layout(Nb, :auto)
            z = [0.2 + 0.1im, -0.5 + 0.0im]
            kw = (; scale = 6.0, n_random = 3, seed = 5, maxdim = 400, cutoff = 1e-14,
                  dtype = ComplexF64)
            rb = TB.get_nh_dos_points_gpu(Nb, z, 10; kw...)
            rl = TB.get_nh_dos_points_gpu(Nl, z, 10; kw...)
            @test rl ≈ rb rtol = 1e-6
        end
    end
end

end # module LayoutGPUTests
