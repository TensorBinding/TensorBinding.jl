using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Test

# The GPU twins of the correction vectors (gpu/correction_vector.jl, 0.3) against the CPU
# solvers on the systems of test/correction_vector.jl: one frequency (GMRES, MINRES, warm
# start, eta_path, a residual-expansion round, the skipped residual check), inputs already
# on the device (ComplexF32 ones cast to ComplexF64), the site LDOS scan with and without
# an auxiliary factor, the exciton contact probe, the refinement of the impurity level, the
# exact-sum residual on the device, and the keyword checks. Both devices run the same code,
# so they agree to rounding (1e-8 leaves room for a sweep decided differently and still
# catches single precision). Needs a functional CUDA.jl, skipped without one.
@testset "correction vectors on the GPU" begin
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
        TB = TensorBinding
        isdev(t) = !(TB.NDTensors.unwrap_array_type(t) <: Array)
        oncpu(ψ) = !any(j -> isdev(ψ[j]), eachindex(ψ))
        ongpu(ψ) = all(j -> isdev(ψ[j]), eachindex(ψ))
        is_c64(ψ) = all(j -> eltype(ψ[j]) === ComplexF64, eachindex(ψ))
        near(a, b) = abs(a - b) <= 1          # a singular value at the cutoff may tip a bond
        msg(f) = try f(); "" catch e sprint(showerror, e) end

        # 64-site chain, attractive impurity at site 20 (a bound level below the band)
        H = TB.get_Hamiltonian("chain_1d", 1.0; L = 6, layout = :binary)
        v = zeros(64); v[20] = -2.0
        TB.add_onsite!(H, v; tol = 1e-14)
        b = TB.probe_state(H, 20)

        # one frequency: G as on the CPU, x back on the CPU in ComplexF64
        for (ω, η, solver) in ((0.3, 0.05, :gmres), (-2.8, 1e-3, :gmres), (0.3, 0.05, :minres))
            rc = TB.get_correction_vector(H, b, ω; eta = η, solver)
            rg = get_correction_vector_gpu(H, b, ω; eta = η, solver)
            @test rg.converged
            @test rg.G ≈ rc.G rtol = 1e-8
            @test oncpu(rg.x) && is_c64(rg.x)
            @test near(rg.maxlinkdim, rc.maxlinkdim)
        end
        # a warm start from a CPU vector; inputs already on the device
        rc = TB.get_correction_vector(H, b, 0.35; eta = 0.05)
        x0 = TB.get_correction_vector(H, b, 0.3; eta = 0.05).x
        @test get_correction_vector_gpu(H, b, 0.35; eta = 0.05, x0).G ≈ rc.G rtol = 1e-8
        rd = get_correction_vector_gpu(TB._to_gpu(H.mpo, ComplexF64), TB._to_gpu(b, ComplexF64),
                                       0.35; eta = 0.05)
        @test rd.G ≈ rc.G rtol = 1e-8
        @test oncpu(rd.x)
        # ComplexF32 on the device: cast to ComplexF64 there, so the solution for the rounded
        # operator, which the CPU reproduces from the same rounded tensors
        H32, b32 = TB._to_gpu(H.mpo, ComplexF32), TB._to_gpu(b, ComplexF32)
        @test is_c64(TB._cv_device_c64(H32)) && ongpu(TB._cv_device_c64(H32))
        r32 = get_correction_vector_gpu(H32, b32, 0.3; eta = 0.05)
        @test r32.G ≈ TB.get_correction_vector(TB._to_cpu_mpo(H32), TB._to_cpu_mps(b32), 0.3;
                                               eta = 0.05).G rtol = 1e-8
        @test oncpu(r32.x) && is_c64(r32.x)
        # continuation in η, and a forced failure that runs one residual expansion
        @test get_correction_vector_gpu(H, b, -2.8; eta = 1e-3, eta_path = (0.1, 0.01)).G ≈
              TB.get_correction_vector(H, b, -2.8; eta = 1e-3, eta_path = (0.1, 0.01)).G rtol = 1e-8
        bad  = get_correction_vector_gpu(H, b, 0.3; eta = 0.05, maxdim = 2, seed_maxdim = 2, rounds = 1)
        badc = TB.get_correction_vector(H, b, 0.3; eta = 0.05, maxdim = 2, seed_maxdim = 2, rounds = 1)
        @test !bad.converged && bad.rounds == 1
        @test bad.residual ≈ badc.residual rtol = 1e-6
        # above the size guard: the residual from zip-up products on the device, and the
        # expansion round on it (the stall of test/bugfix_cv_stall.jl: h·ΣZ + t·X⊗…⊗X from
        # x0 = |0…0⟩, the operator at bond 48), also for a probe without link indices (padded
        # on the device); a bond dimension bound that binds gives Inf, and where nothing fits,
        # NaN; neither is converged
        old = TB._RESIDUAL_MAX_ELEMENTS[]
        try
            sq = siteinds("Qubit", 6)
            os = OpSum()
            for j in 1:6
                os += 0.5, "Z", j
            end
            os += (0.8, Iterators.flatten(("X", j) for j in 1:6)...)
            Hq = +(fill(0.0625 * MPO(os, sq), 16)...; alg = "directsum")
            bq = MPS(sq, "0")
            gq = (5.0 + 0.1im) / ((-1.0 + 0.1im) * (5.0 + 0.1im) - 0.64)
            TB._RESIDUAL_MAX_ELEMENTS[] = 4096.0                # md ≥ 4 at χ ≤ 3
            rq  = get_correction_vector_gpu(Hq, bq, 2.0; eta = 0.1, x0 = bq)
            rqc = TB.get_correction_vector(Hq, bq, 2.0; eta = 0.1, x0 = bq)
            @test rq.residual_method === :product && rq.converged && rq.rounds >= 1
            @test rq.G ≈ rqc.G rtol = 1e-8
            @test rq.G ≈ gq rtol = 1e-8
            bn = MPS([state(sq[j], "0") for j in 1:6])
            rn = get_correction_vector_gpu(Hq, bn, 2.0; eta = 0.1, x0 = bq)
            @test rn.residual_method === :product && rn.converged
            @test rn.G ≈ gq rtol = 1e-8
            # the Krylov seed of a cold start from zip-up products on the device
            # (test/bugfix_cv_seed.jl; 27648 numbers in the density-matrix product, above
            # 3·4096), also from a probe without link indices
            @test TB._apply_dm_elements(Hq, bq) > 3 * 4096
            sc = TB._cv_krylov_seed(Hq, bq, 40; maxdim = 64, cutoff = 1e-12)
            sg = TB._cv_krylov_seed(TB._to_gpu(Hq, ComplexF64), TB._to_gpu(bq, ComplexF64), 40;
                                    maxdim = 64, cutoff = 1e-12)
            @test !(TB.NDTensors.unwrap_array_type(sg[1]) <: Array)
            sh = TB._to_cpu_mps(sg)
            @test abs(inner(sh, sc)) / (norm(sh) * norm(sc)) ≈ 1 atol = 1e-10
            for p in (bq, bn)
                rs0 = get_correction_vector_gpu(Hq, p, 2.0; eta = 0.1, rounds = 0)
                @test rs0.residual_method === :product && rs0.converged
                @test rs0.G ≈ gq rtol = 1e-8
            end
            xq = +(gq * bq, (0.8 * gq / (5.0 + 0.1im)) * MPS(sq, "1"); alg = "directsum")
            TB._RESIDUAL_MAX_ELEMENTS[] = 800.0                # md = 1 at χ = 2
            ri = @test_logs (:warn, r"could not be certified") match_mode = :any get_correction_vector_gpu(
                     Hq, bq, 2.0; eta = 0.1, x0 = xq, rounds = 0)
            @test isinf(ri.residual) && !ri.converged
            TB._RESIDUAL_MAX_ELEMENTS[] = 1.0
            rs = @test_logs (:warn, r"could not be evaluated") match_mode = :any get_correction_vector_gpu(
                     H, b, 0.3; eta = 0.05)
            @test isnan(rs.residual) && !rs.converged
        finally
            TB._RESIDUAL_MAX_ELEMENTS[] = old
        end
        # the keyword checks name the twin and come before any upload
        @test_throws ArgumentError get_correction_vector_gpu(H, b, 0.3; type = ComplexF32)
        @test_throws ArgumentError get_ldos_cv_gpu(H, 20, [0.3]; dtype = ComplexF64)
        @test_throws ArgumentError get_correction_vector_gpu(H, b, 0.3; solver = :cg)
        @test occursin("get_correction_vector_gpu: eta",
                       msg(() -> get_correction_vector_gpu(H, b, 0.3; eta = 0.0)))

        # the site LDOS scan, vector and scalar forms
        ωs = (-2.0, 0.3, 2.5)
        sc = get_ldos_cv(H, 20, ωs; eta = 0.05)
        sg = get_ldos_cv_gpu(H, 20, ωs; eta = 0.05)
        @test all(sg.converged)
        @test sg.ldos ≈ sc.ldos rtol = 1e-8
        @test all(near.(sg.maxlinkdims, sc.maxlinkdims))
        one = get_ldos_cv_gpu(H, 20, 0.3; eta = 0.05)
        @test one.ldos isa Float64 && one.converged isa Bool && one.maxlinkdim isa Int
        @test one.ldos ≈ get_ldos_cv(H, 20, 0.3; eta = 0.05).ldos rtol = 1e-8
        @test occursin("use get_correction_vector_gpu",
                       msg(() -> get_ldos_cv_gpu(H, 20, ωs; eta = 0.05, x0 = b)))
        @test_throws BoundsError get_ldos_cv_gpu(H, 65, ωs)

        # an auxiliary factor: the two spin sectors summed, and one selected
        Hs = TB.get_Hamiltonian("chain_1d", 1.0; L = 4, layout = :binary)
        TB.add_spin!(Hs)
        @test get_ldos_cv_gpu(Hs, 5, 0.4; eta = 0.2).ldos ≈
              get_ldos_cv(Hs, 5, 0.4; eta = 0.2).ldos rtol = 1e-8
        @test get_ldos_cv_gpu(Hs, 5, 0.4; eta = 0.2, spin_proj = true, proj_s = 1).ldos ≈
              get_ldos_cv(Hs, 5, 0.4; eta = 0.2, spin_proj = true, proj_s = 1).ldos rtol = 1e-8

        # the exciton contact probe (16-site chain, attractive contact U = 2), one frequency
        # in the continuum: a GPU scan of this small register takes about 15 s a frequency
        He = TB.exciton_hamiltonian("chain_1d", 1.0, x -> 2.0; L = 4)
        ec = get_exciton_ldos_cv(He, 7, -3.2; eta = 0.05)
        eg = get_exciton_ldos_cv_gpu(He, 7, -3.2; eta = 0.05)
        @test eg.converged
        @test eg.ldos ≈ ec.ldos rtol = 1e-8
        @test near(eg.maxlinkdim, ec.maxlinkdim)
        @test occursin("use get_ldos_cv_gpu", msg(() -> get_exciton_ldos_cv_gpu(H, 3, [0.0])))

        # the impurity level: energy and weight as on the CPU, x back on the CPU
        bc = refine_bound_state(H, b, -2.7)
        bg = refine_bound_state_gpu(H, b, -2.7)
        @test bg.converged
        @test bg.energy ≈ bc.energy atol = 1e-10
        @test bg.weight ≈ bc.weight rtol = 1e-8
        @test oncpu(bg.x) && is_c64(bg.x)
        @test occursin("refine_bound_state_gpu", msg(() -> refine_bound_state_gpu(H, b, -2.7; eta = 1e-2)))
        @test_throws ArgumentError refine_bound_state_gpu(H, b, -2.7; eta_steps = ())

        # the residual check on the device
        z  = ComplexF64(-2.8 + 1e-3im)
        Hg, bgpu = TB._to_gpu(H.mpo, ComplexF64), TB._to_gpu(b, ComplexF64)
        # far from the solution (two sweeps from the probe): the exact sum as on the CPU
        xr = TB._cv_sweeps(H.mpo, b, b, z; nsweeps = 2, solver = :gmres, maxdim = 400,
                           cutoff = 1e-12, tol = 1e-10, krylovdim = 30, maxiter = 30)
        @test TB._linsolve_residual_exact(Hg, bgpu, TB._to_gpu(xr, ComplexF64), z, -1.0) ≈
              TB._linsolve_residual_exact(H.mpo, b, xr, z, -1.0) rtol = 1e-10
        # converged: the inner products read as their floor; a threshold at half the floor
        # lies inside it on both devices, so the exact branch runs, and the two exact values
        # agree within their own floor
        xs = TB.get_correction_vector(H, b, -2.8; eta = 1e-3).x
        xg = TB._to_gpu(xs, ComplexF64)
        ic = TB._linsolve_residual(H.mpo, b, xs, z, -1.0)
        fc = TB._linsolve_residual(H.mpo, b, xs, z, -1.0; threshold = 0.5 * ic.floor)
        fg = TB._linsolve_residual(Hg, bgpu, xg, z, -1.0; threshold = 0.5 * ic.floor)
        @test fc.method === :exact && fg.method === :exact
        @test fg.residual ≈ fc.residual atol = 2 * fc.floor

        # product = :sketch (0.3.1) runs on the CPU only: refused on device tensors before any
        # work, by the correction vectors, the kernel, the recursions and haydock_cf
        sk(f) = occursin("on the CPU", msg(f))    # "runs" (the solvers), "run" (the kernel)
        @test sk(() -> get_correction_vector_gpu(H, b, 0.3; product = :sketch))
        @test sk(() -> TB.get_correction_vector(Hg, bgpu, 0.3; product = :sketch))
        @test occursin("device", msg(() -> TB._sketch_apply(Hg, bgpu; cutoff = 1e-12)))
        @test sk(() -> TB.chebyshev_foreach((n, T) -> nothing, Hg, bgpu, 4; maxdim = 8,
                                            cutoff = 1e-10, product = :sketch))
        Ig = TB._to_gpu(MPO(H.sites, "Id"), ComplexF64)
        @test sk(() -> TB.chebyshev_foreach((n, T) -> nothing, Hg, Ig, 4; maxdim = 8,
                                            cutoff = 1e-10, product = :sketch))
        @test sk(() -> TB.haydock_cf(Hg, Ig, 3; product = :sketch))
        # a default :sketch takes the product of 0.3 on device tensors, the start unread
        @test TB._resolve_product(:kpm_vector, nothing, Hg; start = true) === :densitymatrix
        @test TB._resolve_product(:kpm_vector, nothing, Hg, bgpu; start = bgpu) === :densitymatrix
        # the Haydock default from a basis operator on the device: the zip-up, which runs there
        p3 = TB.probe_state(H, 3)
        Sg = TB._to_gpu(outer(p3', p3), ComplexF64)
        @test TB._resolve_product(:haydock, nothing, Hg, Sg; start = Sg) === :zipup
        @test length(TB.haydock_cf(Hg, Sg, 3)[1]) == 3
        # the purifications' default (:sketch, 0.3.1) on device tensors: the zip-up loop
        @test TB._resolve_product(:purification, nothing, Hg) === :zipup
        @test TB._purification_product(nothing, "mcweeny_purify", Ig) === :zipup
        @test sk(() -> TB.mcweeny_purify(Ig; maxiters = 1, product = :sketch))
    end
end
