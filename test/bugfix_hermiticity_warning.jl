using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Test

# The purifications, the KPM density, `sign_mpo`, the markers and the GPU SCF loop assume a
# Hermitian H. A non-Hermitian one showed up only as a purification that stalls, with
# nothing pointing at H (a Haldane H of 0.2's `add_hopping_2D!`, ‖H − H†‖/‖H‖ = 5e-3). They
# now warn above ‖H − H†‖/‖H‖ = 1e-6, once per session and entry (`_warn_nonhermitian`,
# physics/Purification.jl; the SCF loops under their own name), and compute as before. Hermitian builds stay at the √eps floor
# of the defect, below 1e-7.
@testset "Hermiticity warning of the purifications and markers" begin
    TB = TensorBinding
    # the Hermiticity warnings among the logs of `f()`, by the label that opens them
    function herm_warnings(f)
        logs, _ = Test.collect_test_logs(f; min_level = Base.CoreLogging.Warn)
        return [first(split(string(l.message), ':')) for l in logs
                if occursin("is not Hermitian", string(l.message))]
    end
    # H + iε·Id: anti-Hermitian part ε·Id, so ‖H − H†‖/‖H‖ = 2ε√D/‖H‖
    nonhermitian(H, ε = 1e-4) =
        TB.TBHamiltonian(H; mpo = +(H.mpo, (ε * im) * MPO(H.sites, "Id"); alg = "directsum"))

    chain() = TB.get_Hamiltonian("chain_1d", 1.0; L = 5, layout = :binary)
    H = chain(); Hb = nonhermitian(H)          # the same sites
    sites = collect(H.sites)
    @test TB._hermiticity_defect(H.mpo) < 1e-7
    dbad = TB._hermiticity_defect(Hb.mpo)
    @test 1e-6 < dbad < 1e-3
    @test TB._warn_nonhermitian(H.mpo, "test") < 1e-7

    @testset "Hermitian H: no warning" begin
        for kw in ((; method = :mcweeny), (; method = :sp2), (; method = :kpm, Ncheb = 20))
            @test isempty(herm_warnings(() -> TB.get_density(chain(); kw...)))
        end
        @test isempty(herm_warnings(() -> TB.purification_initial_guess(H.mpo, 3.0, sites)))
        @test isempty(herm_warnings(() -> TB.sign_mpo(H.mpo, sites; scale = 3.0)))
        H2 = TB.get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :binary)
        @test isempty(herm_warnings(() -> TB.chern_marker(H2; method = :mcweeny)(1)))
    end

    @testset "non-Hermitian H: one warning per entry, results as before" begin
        @test herm_warnings(() -> TB.get_density(nonhermitian(chain()))) == ["purification"]
        @test herm_warnings(() -> TB.get_density(nonhermitian(chain()); method = :sp2)) ==
              ["purification"]
        @test herm_warnings(() -> TB.get_density(nonhermitian(chain()); method = :kpm,
                                              Ncheb = 20)) == ["KPM density"]
        @test herm_warnings(() -> TB.mcweeny_purify(nonhermitian(chain()))) == ["purification"]
        @test herm_warnings(() -> TB.purification_initial_guess(Hb.mpo, 3.0, sites)) ==
              ["purification"]
        @test herm_warnings(() -> TB.sign_mpo(Hb.mpo, sites; scale = 3.0)) == ["sign_mpo"]
        H2 = nonhermitian(TB.get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :binary))
        @test herm_warnings(() -> TB.chern_marker(H2; method = :mcweeny)(1)) == ["purification"]
        # the drho functions build two guesses per frequency: still one warning per session
        @test herm_warnings(() -> TB.get_dos_drho(nonhermitian(chain()), [-0.5, 0.5])) ==
              ["purification"]

        # the warning changes nothing: the same McWeeny run from the same guess
        Hc = nonhermitian(chain())
        logs, P = Test.collect_test_logs(() -> TB.get_density(Hc))   # (kept out of the log)
        @test any(l -> occursin("is not Hermitian", string(l.message)), logs)
        ρ0 = TB._linear_density_guess(Hc.mpo, MPO(Hc.sites, "Id"); ϵF = 0.0,
                                      center = Hc.center, scale = Hc.scale, maxdim = 40)
        @test TB._mpo_distance(P, TB.mcweeny_purify(ρ0)) < 1e-14
    end

    @testset "32-bit MPOs are checked in double precision" begin
        to32(M) = MPO([ITensors.NDTensors.Adapt.adapt(ComplexF32, t) for t in M])
        @test TB._warn_nonhermitian(to32(H.mpo), "test") < 1e-6     # √eps(Float32) ≈ 3e-4
        @test isempty(herm_warnings(() -> TB._warn_nonhermitian(to32(H.mpo), "test32")))
        @test herm_warnings(() -> TB._warn_nonhermitian(to32(Hb.mpo), "test32")) == ["test32"]
    end

    # The Hartree-Fock loop of examples/manybody/scf_examples.ipynb: the zip-up density
    # matrix is not Hermitian (1.6e-4 here). Up to 0.3.0 the Fock term −V∘ρ copied it and the
    # next purification warned; since 0.3.1 the Fock builder is given (ρ + ρ†)/2 and every
    # product stays quiet.
    @testset "SCF loop with a Fock term" begin
        Vf(i, j) = i == j ? 0.0 : 0.8 * exp(-abs(i - j) / 4.0) / sqrt((i - j)^2 + 0.7^2)
        Hf = TB.get_Hamiltonian("chain_1d", 1.0; L = 3, scale = 4.0, layout = :binary)
        TB.add_interaction!(Hf, Vf; channel = :hartree, maxbonddim = 80)
        TB.add_interaction!(Hf, Vf; channel = :fock, maxbonddim = 80)
        hb = TB.dense_hartree_builder(Hf.interaction_mpo, 3, Hf.sites; background = 0.5,
                                      maxdim = 100, cutoff = 1e-8)
        fb = TB.fock_exchange_builder(Hf.fock_mpo; sign = -1, maxdim = 120, cutoff = 1e-8)
        ρ0 = TB.get_mps(3, Hf.sites, n -> 0.5 + 0.04 * (-1)^n; type = Float64, tol = 1e-10)
        hf(product) = TB.scf_meanfield(Hf, hb; fock_builder = fb, initial_density = ρ0,
                                       density_method = :mcweeny, Nel = 4, scale = 4.5,
                                       max_scf_iter = 2, mix = 0.65, maxdim = 120,
                                       cutoff = 1e-8, purif_maxiter = 35, purif_tol = 1e-6,
                                       product, verbose = false)
        for product in (:zipup, :densitymatrix, nothing)            # nothing: :sketch (0.3.1)
            @test isempty(herm_warnings(() -> hf(product)))
        end
        # the Hermitian part the builder is given: (ρ + ρ†)/2, Hermitian to rounding
        ρn = +(0.5 * MPO(Hf.sites, "Id"), 1e-3im * Hf.mpo; alg = "directsum")  # ρ − ρ† ≠ 0
        ρh = TB._hermitian_part(ρn)
        dn = TB._mpo_dense_matrix(ρn)
        @test TB._mpo_dense_matrix(ρh) ≈ (dn + dn') / 2 atol = 1e-14
        @test TB._hermiticity_defect(ρn) > 1e-4 && TB._hermiticity_defect(ρh) < 1e-7
        # a loop with a non-Hermitian H0: the warning points at H0, under the loop's name, so
        # in one session (one logger) a non-Hermitian H purified after it still gets its own
        # warning; before 0.3, both shared "purification"
        Hs = TB.get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :binary)
        TB.add_spin!(Hs)
        mag() = TB.scf_magnetic_hubbard(nonhermitian(Hs), 1.0; scale = 3.0, max_scf_iter = 1,
                                        verbose = false)
        logs, _ = Test.collect_test_logs(mag; min_level = Base.CoreLogging.Warn)
        msgs = [string(l.message) for l in logs if occursin("is not Hermitian", string(l.message))]
        @test length(msgs) == 1 && startswith(only(msgs), "scf_magnetic_hubbard: the mean-field H") &&
              occursin("Check how H0 was built", only(msgs))
        @test herm_warnings(() -> (mag(); TB.get_density(nonhermitian(chain())))) ==
              ["scf_magnetic_hubbard", "purification"]
    end

    @testset "GPU SCF loop" begin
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
            Hs = TB.get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :binary)
            TB.add_spin!(Hs)
            run(H0) = TB.scf_magnetic_hubbard_gpu(H0, 1.0; scale = 3.0, max_scf_iter = 1,
                                               verbose = false)
            @test isempty(herm_warnings(() -> run(Hs)))
            @test herm_warnings(() -> run(nonhermitian(Hs))) == ["scf_magnetic_hubbard_gpu"]
        end
    end
end
