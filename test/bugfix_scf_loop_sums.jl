# The SCF loops at large sizes (0.3). Up to 0.2 the loops' own profile sums (the Hartree
# coefficient ρ − background, the mixing of densities and gaps) ran ITensorMPS's default MPS `+`
# at the solver's cutoff 1e-8: a 0.1 bump on one site of a 0.5 profile, right at 2^18 sites,
# was lost from 2^20 (in ρ − 0.5 because that `+` weighs its cutoff against the inputs, in the
# mixing because the bump is ~1/N of the profile). They are now exact sums truncated at the
# tighter of the cutoff and the term-sum rule (right to 1e-14 up to 2^30 sites). The
# purification inside the loops ran the zip-up product at 1e-8, which loses an impurity of the
# density matrix from about 2^14 sites: the loops take a `product` keyword (the density-matrix
# product with `cutoff = nothing` keeps it, and the sketch, their default since 0.3.1) and warn
# on the zip-up path from 2^12 sites.
module SCFLoopSumsTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

bits(nb, n) = [((n >> (nb - i)) & 1) + 1 for i in 1:nb]
evalmps(ψ, b) = (T = ITensor(1.0); for i in eachindex(ψ); T *= ψ[i] * onehot(siteind(ψ, i) => b[i]); end; scalar(T))
basis_mps(sites, L, n) = MPS(sites, [string(b - 1) for b in bits(L, n)])
val(ψ, L, n) = real(evalmps(ψ, bits(L, n)))
# two fed-back iterations at L = 10 (measured 12 Dec): :densitymatrix 8.3e-4 off the dense loop,
# zip-up 2.4e-3; the impurity's density moves by 1.3e-2 from iteration 1 to 2, so a wrong
# Hartree step fails this bound
const TOL_FED = 3e-3

# a gapped chain: t = 1, staggered on-site ±1 (+1 on even sites), a +1 impurity on m = N/2.
# _invalidate_cache! clears H.scale, so the runs below pass `scale = 5.0` (|E| ≤ 3.8 here):
# without it the loop estimates the bounds by DMRG from a random start, and two runs differ.
function impurity_chain(L)
    N = 2^L; m = N ÷ 2
    H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
    s = collect(H.sites)
    stag, _ = TB.staggered_magnetic_initial(H; amplitude = 1.0, background = 0.0)
    pot = +(stag, 1.0 * basis_mps(s, L, m); alg = "directsum")
    H.mpo = TB._sum_terms(H.mpo, TB.mps_to_diagonal_mpo(pot, s); cutoff = TB._sum_cutoff(N))
    TB._invalidate_cache!(H)
    return H, N, m
end

@testset "SCF loop sums and product at large sizes" begin
    @testset "profile sums keep a one-site bump at L = 28" begin
        L = 28; N = 2^L; m = N ÷ 2
        H0 = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
        s = collect(H0.sites)
        flat = TB.constant_mps(s, 0.5)
        rho = +(flat, 0.1 * basis_mps(s, L, m); alg = "directsum")
        probes = (0, m - 1, m, m + 1, N - 1)
        V = TB.extract_diagonal_to_mps(TB._local_hartree_from_density(rho, s, 2.0, 0.5;
                                                                      maxdim = 100, cutoff = 1e-8))
        @test [val(V, L, n) for n in probes] ≈ [0, 0, 0.2, 0, 0] atol = 1e-10
        mixd = TB._sum_profiles(0.4 * rho, 0.6 * flat; maxdim = 100, cutoff = 1e-8)
        @test [val(mixd, L, n) for n in probes] ≈ [0.5, 0.5, 0.54, 0.5, 0.5] atol = 1e-10
        Vnn = TB.pair_distance_interaction_mpo(L, s, 1, 1.0)
        C = TB.extract_diagonal_to_mps(TB.hartree_mpo_from_density(rho, Vnn, s; background = 0.5,
                                                                  maxdim = 100, cutoff = 1e-8))
        @test [val(C, L, n) for n in (m - 2, m - 1, m, m + 1, m + 2)] ≈ [0, 0.1, 0, 0.1, 0] atol = 1e-10
        cdw = TB.cdw_hartree_builder(2.0; background = 0.5)
        @test val(TB.extract_diagonal_to_mps(cdw(rho, s)), L, m) ≈ 0.2 atol = 1e-10
    end

    @testset "profile sums keep a one-site bump, anti-mirror 2^14 × 2^14" begin
        L, Lx = 28, 14; Nx = 2^Lx
        H0 = get_Hamiltonian("square_2d", 1.0; L, Lx, layout = :antimirror)
        s = collect(H0.sites)
        nb = Nx ÷ 2 + (2^(L - Lx) ÷ 2) * Nx
        st(n) = replace_siteinds(TB.layout_state(H0, n), s)
        v(F, n) = real(inner(replace_siteinds(st(n), siteinds(F)), F))
        flat = TB.constant_mps(s, 0.5)
        rho = +(flat, 0.1 * st(nb); alg = "directsum")
        probes = (0, nb - 1, nb, nb + Nx)
        V = TB.extract_diagonal_to_mps(TB._local_hartree_from_density(rho, s, 2.0, 0.5;
                                                                      maxdim = 100, cutoff = 1e-8))
        @test [v(V, n) for n in probes] ≈ [0, 0, 0.2, 0] atol = 1e-10
        mixd = TB._sum_profiles(0.4 * rho, 0.6 * flat; maxdim = 100, cutoff = 1e-8)
        @test [v(mixd, n) for n in probes] ≈ [0.5, 0.5, 0.54, 0.5] atol = 1e-10
        # the kernel product, V = H0's own hopping MPO: 0.1 × the bond on the four neighbours
        C = TB.extract_diagonal_to_mps(TB.hartree_mpo_from_density(rho, H0.mpo, s; background = 0.5,
                                                                  maxdim = 100, cutoff = 1e-8))
        bond(n) = real(inner(prime(st(n)), H0.mpo, st(nb)))
        @test abs(bond(nb + 1)) ≈ 1.0 atol = 1e-8
        @test [v(C, n) for n in (nb - 1, nb, nb + 1, nb + Nx)] ≈
              [0.1 * bond(nb - 1), 0, 0.1 * bond(nb + 1), 0.1 * bond(nb + Nx)] atol = 1e-10
    end

    @testset "one magnetic SCF iteration keeps an impurity with a true-metric product" begin
        Hr, Nr, mr = impurity_chain(8)                 # dense reference (the density is local)
        A = Matrix(TB._mpo_dense_matrix(Hr.mpo)); A = (A + A') / 2
        F = eigen(Hermitian(A)); P = F.vectors[:, 1:(Nr ÷ 2)] * F.vectors[:, 1:(Nr ÷ 2)]'
        nref = real(P[mr + 1, mr + 1]); nbulk = real(P[Nr ÷ 4 + 1, Nr ÷ 4 + 1])
        @test nbulk - nref > 0.06                      # the contrast the loop must keep

        L = 20
        H, N, m = impurity_chain(L)
        flat = TB.constant_mps(collect(H.sites), 0.5)
        run(; kw...) = TB.scf_magnetic_hubbard(H, 1.0; initial_up = flat, initial_dn = flat,
            Nel_up = N ÷ 2, Nel_dn = N ÷ 2, max_scf_iter = 1, scale = 5.0, verbose = false, kw...)
        rd = run(; product = :densitymatrix)
        nd = TB.extract_diagonal_to_mps(rd.density_up_mpo)
        @test abs(val(nd, L, m) - nref) < 1e-2     # 2.25e-3 measured; zip-up 6.5e-2
        @test abs(val(nd, L, N ÷ 4) - nbulk) < 1e-2
        # the mixing keeps it: 0.4·n + 0.6·0.5
        @test val(rd.rho_up, L, m) ≈ 0.4 * val(nd, L, m) + 0.3 atol = 1e-12
        # the zip-up (the default up to 0.3.0) warns at this size and loses the impurity (6.5e-2,
        # not pinned here); the default :sketch (0.3.1) does not warn and keeps it
        @test_logs (:warn, r"zip-up product") match_mode = :any run(; product = :zipup)
        @test_logs min_level = Base.CoreLogging.Warn run(; product = :densitymatrix)
        rs = @test_logs min_level = Base.CoreLogging.Warn run()
        @test abs(val(TB.extract_diagonal_to_mps(rs.density_up_mpo), L, m) - nref) < 1e-2  # 2.2e-3 measured
    end

    @testset "two fed-back iterations (a non-zero Hartree term) against the dense loop" begin
        L = 10
        H, N, m = impurity_chain(L)
        A = Matrix(TB._mpo_dense_matrix(H.mpo)); A = real((A + A') / 2)
        ρ = fill(0.5, N); nref = Float64[]
        for _ in 1:2                                   # U = 1, background 0.5, up = dn, mix 0.4
            F = eigen(Symmetric(A + Diagonal(ρ .- 0.5)))
            n = vec(sum(abs2, F.vectors[:, 1:(N ÷ 2)]; dims = 2))
            push!(nref, n[m + 1]); ρ = 0.4 .* n .+ 0.6 .* ρ
        end
        flat = TB.constant_mps(collect(H.sites), 0.5)
        r = TB.scf_magnetic_hubbard(H, 1.0; initial_up = flat, initial_dn = flat, Nel_up = N ÷ 2,
                                    Nel_dn = N ÷ 2, max_scf_iter = 2, scale = 5.0, verbose = false,
                                    product = :densitymatrix)
        @test abs(val(TB.extract_diagonal_to_mps(r.density_up_mpo), L, m) - nref[2]) < TOL_FED
        @test abs(val(r.rho_up, L, m) - ρ[m + 1]) < TOL_FED
    end

    @testset "cutoff = nothing is the 0.2 purification cutoff on the zip-up path" begin
        H, N, m = impurity_chain(6)
        flat = TB.constant_mps(collect(H.sites), 0.5)
        run(; kw...) = TB.scf_magnetic_hubbard(H, 1.0; initial_up = flat, initial_dn = flat,
            max_scf_iter = 2, scale = 5.0, verbose = false, kw...)
        r0 = run(; product = :zipup); r1 = run(; product = :zipup, cutoff = 1e-8)
        @test TB._mpo_distance(r0.density_up_mpo, r1.density_up_mpo) < 1e-12
        @test_logs min_level = Base.CoreLogging.Warn run(; product = :zipup)   # small: no warning
    end

    # Each channel's density matrix against the exact projector of the run's own mean-field H.
    # Measured 12 Dec: :densitymatrix 8e-9 to 7e-5 off; the zip-up 4e-4 to 8e-4 even on these
    # 8 to 16 states (not idempotent to 4e-4), so the two products do not agree to better.
    @testset "product = :densitymatrix through get_scf (the projector of its own H)" begin
        dm(M) = Matrix(TB._mpo_dense_matrix(M))
        for (ch, L) in ((:cdw, 3), (:magnetic, 3), (:swave, 2), (:pwave, 2))
            r = get_scf(get_Hamiltonian("chain_1d", 1.0; L, layout = :binary), 1.0, ch; scale = 4.0,
                        maxiters = 2, purif_maxiter = 30, maxdim = 30, verbose = false,
                        product = :densitymatrix)
            P, Hm = ch === :magnetic ? (r.density_up_mpo, r.H_up.mpo) : (r.density_mpo, r.ham.mpo)
            Pd = dm(P); A = dm(Hm); A = (A + A') / 2
            nocc = round(Int, real(tr(Pd)))
            @test nocc == size(Pd, 1) ÷ 2                  # half filling / the BdG half
            V = eigen(Hermitian(A)).vectors[:, 1:nocc]
            @test norm(Pd - V * V') < 2e-4
        end
    end

    @testset "keywords" begin
        H = get_Hamiltonian("chain_1d", 1.0; L = 4, layout = :binary)
        err(f) = try f(); "" catch e; sprint(showerror, e) end
        @test occursin("scf_magnetic_hubbard: product is",
                       err(() -> TB.scf_magnetic_hubbard(H, 1.0; product = :fit, verbose = false)))
        @test occursin("scf_meanfield: product is",
                       err(() -> get_scf(H, 1.0, :cdw; product = :fit, verbose = false)))
        @test occursin("scf_pwave_equalspin: product is",
                       err(() -> get_scf(H, 1.0, :pwave; product = :fit, verbose = false)))
        @test occursin("scf_swave_superconducting: product is",
                       err(() -> get_scf(H, 1.0, :swave; product = :fit, verbose = false)))
    end
end

end # module SCFLoopSumsTests
