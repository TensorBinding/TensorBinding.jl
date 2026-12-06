# The KPM spectral methods in the anti-mirror layout (layout plan, phase A3;
# solvers/kpm/layout_kpm.jl): the spatial LDOS (MPS and MPO modes, sublattice resolved and
# averaged, single sectors), the online LDOS and the stochastic and trace DOS of
# Hamiltonians with their auxiliary factors at the centre (on separate sites, the default,
# and fused), against the same calls on the binary Hamiltonian. Exact recursions (small registers, a tight cutoff and a high bond cap), so
# the two layouts agree to rounding; the per-axis QFT against analytic torus bands.
module LayoutSpectralTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra
const TB = TensorBinding
using TensorBinding: get_Hamiltonian, add_zeeman!, add_soc!, add_superconductivity!,
                     get_ldos_spatial, get_ldos_online, get_dos_stochastic, get_dos_trace

const KW = (; cutoff = 1e-14, maxdim = 600)
const ω = [-1.3, -0.2, 0.6]

function models()
    hc = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2)            # spin × sublattice
    add_zeeman!(hc, 0.3; direction = :x); add_soc!(hc, 0.1; type = :ising)
    sq = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2)            # Nambu × spin
    add_zeeman!(sq, 0.25; direction = :x); add_superconductivity!(sq, 0.3)
    kg = get_Hamiltonian("kagome", 1.0; L = 4, Lx = 2)               # spin × sublattice, q = 6
    add_zeeman!(kg, 0.2; direction = :y)
    out = Pair{String, TB.TBHamiltonian}["honeycomb × spin" => hc, "BdG × spin" => sq,
                                        "kagome × spin" => kg]
    for (_, H) in out
        H.scale, H.center = 5.0, 0.0
    end
    return out
end

@testset "KPM spectral methods in the anti-mirror layout" begin

@testset "$name, $(fused ? "fused" : "separate") centre sites" for (name, Hb) in models(),
                                                                  fused in (false, true)
    # the default (each factor on its own site) and the fused layout (fuse = true)
    Hl = fused ? TB.to_layout(Hb, TB.AntiMirrorLayout(Hb; fuse = true, order = :canonical)) :
                 TB.to_layout(Hb, :auto)
    @test TB.site_layout(Hl) isa TB.AntiMirrorLayout && (Hl.aux.fused !== nothing) == fused
    @test Hl.scale == Hb.scale
    for mode in (:mps, :mpo)
        @test get_ldos_spatial(Hl, 12, ω; mode, KW...) ≈ get_ldos_spatial(Hb, 12, ω; mode, KW...) atol = 1e-9
    end
    # one spin sector, and the sublattice averaged (grouped sampling)
    @test get_ldos_spatial(Hl, 12, ω; mode = :mps, proj_s = 2, KW...) ≈
          get_ldos_spatial(Hb, 12, ω; mode = :mps, proj_s = 2, KW...) atol = 1e-9
    @test get_ldos_spatial(Hl, 12, ω; mode = :mpo, proj_s = 1, KW...) ≈
          get_ldos_spatial(Hb, 12, ω; mode = :mpo, proj_s = 1, KW...) atol = 1e-9
    @test get_ldos_online(Hl, 12, 5, ω; KW...) ≈ get_ldos_online(Hb, 12, 5, ω; KW...) atol = 1e-9
    @test get_ldos_online(Hl, 12, 5, ω; spin_proj = true, proj_s = 1, KW...) ≈
          get_ldos_online(Hb, 12, 5, ω; spin_proj = true, proj_s = 1, KW...) atol = 1e-9
    # the stochastic DOS with projected sectors: the same probes (same seed) in both layouts
    @test get_dos_stochastic(Hl, 12, ω; N_sample = 6, spin_proj = true, KW...) ≈
          get_dos_stochastic(Hb, 12, ω; N_sample = 6, spin_proj = true, KW...) atol = 1e-9
    @test get_dos_trace(Hl, 12, ω; KW...) ≈ get_dos_trace(Hb, 12, ω; KW...) atol = 1e-9
    # the block readout: each coarse block read by the label bits of the layout's sites
    @test get_ldos_spatial(Hl, 12, ω; mode = :mpo, reduce = :block, num_x = 2, num_y = 2, KW...) ≈
          get_ldos_spatial(Hb, 12, ω; mode = :mpo, reduce = :block, num_x = 2, num_y = 2, KW...) atol = 1e-9
end

@testset "block readout on a rectangular register (Lx ≠ Ly), with and without a factor" begin
    for spin in (false, true)
        Hb = get_Hamiltonian("square_2d", 1.0; L = 5, Lx = 3)          # 8 × 4 cells
        TB.add_onsite!(Hb, i -> 0.1 * i)                                # no symmetry left
        spin && add_zeeman!(Hb, 0.3; direction = :x)
        Hb.scale, Hb.center = 5.0, 0.0
        Hl = TB.to_layout(Hb, :auto)
        for (nx, ny) in ((4, 2), (2, 4), (8, 1))
            kw = (; mode = :mpo, reduce = :block, num_x = nx, num_y = ny, KW...)
            @test get_ldos_spatial(Hl, 12, ω; kw...) ≈ get_ldos_spatial(Hb, 12, ω; kw...) atol = 1e-9
        end
    end
end

@testset "purification readouts get_ldos_drho / get_dos_drho" begin
    Hb = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2)
    add_zeeman!(Hb, 0.3; direction = :x)                      # spin × sublattice
    Hb.scale, Hb.center = 5.0, 0.0
    Hl = TB.to_layout(Hb, :auto)
    kw = (; dmu = 0.1, maxdim = 400, cutoff = 1e-14, maxiters = 80, tol = 1e-10)
    @test TB.get_dos_drho(Hl, [-0.6, 0.4]; kw...) ≈ TB.get_dos_drho(Hb, [-0.6, 0.4]; kw...) rtol = 1e-5
    # A = (ρ₊ − ρ₋)/(2δμ): the densities' 1e-5 (the policy, relative Frobenius) times 1/(2δμ)
    tolA = 1e-5 / (2 * kw.dmu)
    Ab, Al = TB.get_ldos_drho(Hb, -0.6; kw...), TB.get_ldos_drho(Hl, -0.6; kw...)
    db, dl = TB.layout_diagonal(Hb, Ab), TB.layout_diagonal(Hl, Al)
    @test norm(dl - db) <= tolA * norm(db)
    ab = TB.get_ldos_drho(Hb, -0.6; mode = :mps, kw...)
    al = TB.get_ldos_drho(Hl, -0.6; mode = :mps, kw...)
    db = TB.layout_diagonal(Hb, TB.mps_to_diagonal_mpo(ab, Hb.sites))
    dl = TB.layout_diagonal(Hl, TB.mps_to_diagonal_mpo(al, Hl.sites))
    @test norm(dl - db) <= tolA * norm(db)
end

@testset "get_qpi: the (k_x, k_y) map of a dense KPM reference" begin
    Lx, Ly = 3, 2                                            # Lx ≠ Ly: a linear QFT scrambles
    Hl = get_Hamiltonian("square_2d", 1.0; L = Lx + Ly, Lx, layout = :auto)
    Hl.scale, Hl.center = 4.5, 0.0
    ω, Ncheb, V = [-0.7, 0.5], 30, 1.5
    x0 = 1 + 3 + 2 * 2^Lx                                    # the cell (3, 2), 1-based
    q = TB.get_qpi(Hl, Ncheb, ω; impurity_site = x0, V, maxdim = 400, cutoff = 1e-14)
    # the impurity Hamiltonian's window, estimated as get_qpi does (_invalidate_cache! resets it)
    Hi = deepcopy(Hl)
    Hi.mpo = +(Hi.mpo, TB.to_layout(TB._impurity_mpo(x0, Hl.L, TB.position_sites(Hl), V), Hl);
               cutoff = 1e-14)
    TB._invalidate_cache!(Hi); TB._ensure_scale!(Hi)
    H0 = real(TB._label_matrix(Hl)); N = size(H0, 1)
    H1 = copy(H0); H1[x0, x0] += V
    function ldos(Hm, sc, c)
        _, W, den, _ = TB._kpm_energy_grid(Ncheb, (ω .- c) ./ sc)
        Ht = (Hm - c * I) / sc
        Tm, T = Matrix(1.0I, N, N), Ht
        A = W[1, :]' .* diag(Tm)
        A += W[2, :]' .* diag(T)
        for n in 3:Ncheb
            Tm, T = T, 2Ht * T - Tm
            A += W[n, :]' .* diag(T)
        end
        return A ./ den'
    end
    δA = ldos(H1, Hi.scale, Hi.center) - ldos(H0, Hl.scale, Hl.center)
    Nx, Ny = 2^Lx, 2^Ly
    for iω in eachindex(ω)
        d = δA[:, iω] .- sum(δA[:, iω]) / N
        F = [sum(d[x + y * Nx + 1] * cis(2π * (kx * x / Nx + ky * y / Ny)) for x in 0:Nx-1, y in 0:Ny-1) / sqrt(N)
             for kx in 0:Nx-1, ky in 0:Ny-1]
        want = vec(abs2.(F))                                 # k = k_x + k_y·2^Lx
        @test q[iω, :] ≈ want rtol = 1e-4
        @test sum(q[iω, :]) ≈ sum(abs2, d) rtol = 1e-4         # Parseval: the QFT is unitary
    end
end

@testset "2D momentum diagonal: per-axis QFT on a torus" begin
    # axes of one bit too (QuanticsTCI's QFT builder fails for one bit; the 2-point DFT then)
    for (Lx, Ly) in ((3, 2), (2, 3), (1, 1), (1, 3), (3, 1), (2, 1))
        Hs = get_Hamiltonian("square_2d", 1.0; L = Lx + Ly, Lx, layout = :auto)
        tx, ty, sx, sy = 0.7, 0.4, 0.3, -0.15
        Sx = TB.axis_shift_mpo(Hs, 1, 0; boundary = :torus)
        Sy = TB.axis_shift_mpo(Hs, 0, 1; boundary = :torus)
        adj = TB.shift_adjoint_mpo
        terms = [tx * Sx, tx * adj(Sx), ty * Sy, ty * adj(Sy), (im * sx) * Sx, (-im * sx) * adj(Sx),
                 (im * sy) * Sy, (-im * sy) * adj(Sy)]
        W = TB.aux_embed(foldl((a, b) -> +(a, b; cutoff = 1e-14), terms), Hs)
        d = TB.layout_kspace_diagonal(Hs, W; tol = 1e-14, maxdim = 400)
        Nx, Ny = 2^Lx, 2^Ly
        # the momentum convention of conjugate_by_qft (0.3: label = +k, so a 1D chain with
        # t(S + S†) + is(S − S†), S|x⟩ = |x+1⟩, gives 2t cos k + 2s sin k; up to 0.2 − 2s sin k)
        want = [2tx * cos(2π * mx / Nx) + 2ty * cos(2π * my / Ny) +
                2sx * sin(2π * mx / Nx) + 2sy * sin(2π * my / Ny) for my in 0:Ny-1 for mx in 0:Nx-1]
        @test vec(d) ≈ want atol = 1e-12
    end
end

@testset "get_bands: true 2D momenta (anisotropic torus with spin)" begin
    Lx, Ly = 3, 2
    Hs = get_Hamiltonian("square_2d", 1.0; L = Lx + Ly, Lx, layout = :auto)
    tx, ty = 1.0, 0.35
    Sx = TB.axis_shift_mpo(Hs, 1, 0; boundary = :torus)
    Sy = TB.axis_shift_mpo(Hs, 0, 1; boundary = :torus)
    adj = TB.shift_adjoint_mpo
    sx = 0.3                                             # odd in k: ε(k) ≠ ε(−k)
    W = foldl((a, b) -> +(a, b; cutoff = 1e-14), [tx * Sx, tx * adj(Sx), ty * Sy, ty * adj(Sy),
                                                   (im * sx) * Sx, (-im * sx) * adj(Sx)])
    H = TB.TBHamiltonian(Hs; mpo = TB.aux_embed(W, Hs))
    add_zeeman!(H, 0.4; direction = :z)                  # two copies, E ± 0.2
    sc = 3.2                                             # |ε| ≤ √(4 + 0.36) + 0.7 + 0.2
    H.scale, H.center = sc, 0.0
    ω = collect(range(-2.5, 2.5; length = 21)); Ncheb = 40
    kg = [[k] for k in (0, 1, 3, 9, 26)]                 # labels (ky << Lx) | kx
    A = TB.get_bands(H, Ncheb, 2, ω; k_groups_override = kg, maxdim = 200, cutoff = 1e-12, tol = 1e-12)
    # the exact moments T_n(E/scale) of the two levels, with the package's weights
    Wk, dk = TB._kpm_weight_matrix(Ncheb, ω ./ sc), TB._kpm_denominator(Ncheb, ω ./ sc)
    for (ik, grp) in enumerate(kg)
        kx, ky = grp[1] & (2^Lx - 1), grp[1] >> Lx
        ε = 2tx * cos(2π * kx / 2^Lx) + 2ty * cos(2π * ky / 2^Ly) + 2sx * sin(2π * kx / 2^Lx)   # label = +k
        want = [sum(sum(Wk[n, iω] * cos((n - 1) * acos((ε + h) / sc)) for n in 1:Ncheb)
                    for h in (0.2, -0.2)) / dk[iω] for iω in eachindex(ω)]
        @test A[:, ik] ≈ want atol = 1e-10
    end
    # a k-path on the layout's own Lx returns its ticks
    res = TB.get_bands(H, 20, 2, ω[1:3]; kpath = [:G, :X, :M, :G], kpath_lattice = :square,
                       num_x = 4, maxdim = 100)
    @test res.Ak isa Matrix && length(res.ticks) == 4
end

end # testset

end # module LayoutSpectralTests
