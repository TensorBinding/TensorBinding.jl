# The rule of the term sums (0.3, core/MPOTools.jl §7): the term adders sum their term into
# H exactly (a direct sum of the bonds) and truncate once at max(1e-12/D, 1e-26), D the
# whole site space. Up to 0.2 they used ITensorMPS's density-matrix `+` at min(1e-8, 0.1/D)
# (D along the longer side in 2D), which weighs each term on its own: at large sizes the
# bond across the y mid-line came out scaled by 0.9615 (Rashba, 2^20 × 2^20; one direction,
# so H non-Hermitian) or 0.7273 (nn = 2, 4 × 2^34, binary; 0.81/0.91 in the anti-mirror
# layout), the Rashba wrap of a chain with the spin appended scrambled (from L = 21), a single
# impurity dropped (V = 0.2 on 2^22 sites), and "chern8" 5–10 % ("qc2dsquare" 2.5 %) off per
# element at 2^20 × 2^20. Each element is compared with its value at a bulk cell, or with the
# exact one; tolerances are what the rule guarantees (1e-6 of an element's own size) or the
# rounding of a zero, far from the old code's errors.
# The builds take seconds at L = 40.
module TermSumElementTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra, Logging
const TB = TensorBinding
using TensorBinding: get_Hamiltonian

el(H, n, a, m, b) = TB.layout_element(H, H.mpo, (n, a), (m, b))
lin(x, y, Nx) = x + y * Nx
sq(Lx, Ly; kw...) = get_Hamiltonian("square_2d", 1.0; L = Lx + Ly, Lx, scale = 12.0, kw...)
spins = [(spin = 1,), (spin = 2,)]
nambus = [(nambu = 1,), (nambu = 2,)]
# the 2 × 2 block of a bond (x, y) → (x + dx, y + dy) over the factor values A
block(H, A, x, y, dx, dy, Nx) = [el(H, lin(x, y, Nx), a, lin(x + dx, y + dy, Nx), b) for a in A, b in A]

@testset "term sums keep every element (0.3)" begin

    @testset "the rule and the sum helpers" begin
        @test TB._sum_cutoff(2.0^20) == 1e-12 / 2.0^20
        @test TB._sum_cutoff(2.0^90) == 1e-26
        @test TB._term_cutoff(nothing, 2.0^30, "f") == TB._sum_cutoff(2.0^30)
        @test (@test_logs (:warn, r"whole site space") TB._term_cutoff(1e-8, 2.0^26, "g")) == 1e-8
        @test (@test_logs min_level = Logging.Warn TB._term_cutoff(1e-14, 2.0^26, "h")) == 1e-14
        s = siteinds("Qubit", 3)
        A = MPO(s, "Id"); B = 0.5 * MPO(s, "Z")          # MPO(s, op) has dimension-1 links
        W = TB._sum_terms(A, B; cutoff = 1e-14)
        @test norm(contract(W) - contract(A) - contract(B)) < 1e-13
        # a one-site MPO, and one without link indices
        s1 = siteinds("Qubit", 1)
        @test norm(contract(TB._dsum(MPO(s1, "Id"), MPO(s1, "Z"))) - contract(MPO(s1, "Id") + MPO(s1, "Z"))) < 1e-14
        nolink = MPO([op("Z", s[1]), op("Id", s[2]), op("Id", s[3])])
        @test norm(contract(TB._dsum(nolink, A)) - contract(nolink) - contract(A)) < 1e-13
    end

    @testset "2D Rashba and p_x + i p_y across the y mid-line, 2^20 × 2^20" begin
        Lx = Ly = 20; Nx, Ny = 2^Lx, 2^Ly
        for λ in (0.2, 1e-3)
            H = sq(Lx, Ly; layout = :auto); TB.add_soc!(H, λ; type = :rashba)
            ref = block(H, spins, 6, 6, 0, 1, Nx)                    # a bulk y bond
            @test abs(ref[1, 2]) ≈ λ rtol = 1e-9
            for x in (0, Nx ÷ 2)
                B = block(H, spins, x, Ny ÷ 2 - 1, 0, 1, Nx)
                @test maximum(abs.(B .- ref)) <= 1e-9 * λ + 1e-12
                # Hermitian: the bond back is the adjoint
                @test maximum(abs.(block(H, spins, x, Ny ÷ 2, 0, -1, Nx) .- B')) <= 1e-9 * λ + 1e-12
            end
        end
        H = sq(Lx, Ly; layout = :auto); TB.add_superconductivity!(H, 0.2; pairing = :px_ipy)
        ref = block(H, nambus, 6, 6, 0, 1, Nx)
        for x in (0, Nx ÷ 2)
            @test maximum(abs.(block(H, nambus, x, Ny ÷ 2 - 1, 0, 1, Nx) .- ref)) <= 1e-9
        end
    end

    @testset "add_hopping!(nn = 2) on 4 × 2^34, both layouts" begin
        Lx, Ly = 2, 34; Nx, Ny = 2^Lx, 2^Ly
        for lay in (:auto, :binary), t2 in (0.5, 1e-3)
            H = sq(Lx, Ly; layout = lay); TB.add_hopping!(H, t2; nn = 2)
            e(x, y, dx, dy) = el(H, lin(x, y, Nx), (;), lin(x + dx, y + dy, Nx), (;))
            for x in (1, 2), (dx, want) in ((0, 1.0), (1, t2), (-1, t2))
                @test e(x, Ny ÷ 2 - 1, dx, 1) ≈ want rtol = 1e-9
                @test e(x + dx, Ny ÷ 2, -dx, -1) ≈ want rtol = 1e-9
            end
            @test abs(el(H, lin(Nx - 1, Ny ÷ 2, Nx), (;), lin(0, Ny ÷ 2 + 1, Nx), (;))) < 1e-12   # row end
        end
    end

    @testset "Rashba and p_x + i p_y across the x mid-line, 2^34 × 4" begin
        Lx, Ly = 34, 2; Nx = 2^Lx
        H = sq(Lx, Ly; layout = :auto); TB.add_soc!(H, 0.2; type = :rashba)
        @test maximum(abs.(block(H, spins, Nx ÷ 2 - 1, 1, 1, 0, Nx) .- block(H, spins, 6, 1, 1, 0, Nx))) <= 1e-9
        H = sq(Lx, Ly; layout = :auto); TB.add_superconductivity!(H, 0.2; pairing = :px_ipy)
        @test maximum(abs.(block(H, nambus, Nx ÷ 2 - 1, 1, 1, 0, Nx) .- block(H, nambus, 6, 1, 1, 0, Nx))) <= 1e-9
    end

    @testset "the Rashba wrap of a chain with the spin appended" begin
        for (L, tol) in ((22, 1e-9), (40, 1e-6)), lay in (:auto, :binary), λ in (0.2, 1e-3)
            H = get_Hamiltonian("chain_1d", 1.0; L, scale = 12.0, layout = lay)
            TB.add_spin!(H; position = lay === :binary ? :post : nothing)
            TB.add_soc!(H, λ; type = :rashba)
            N = 2^L
            # the rule's guarantee, 1e-6 of the element (the old code was off by 0.19 or more)
            @test el(H, N - 1, spins[1], 0, spins[2]) ≈ -λ atol = 1e-6 * λ
            @test el(H, N - 1, spins[2], 0, spins[1]) ≈ λ atol = 1e-6 * λ
            @test abs(el(H, N - 1, spins[1], 0, spins[1])) < tol   # a zero: rounding relative to t = 1
        end
    end

    @testset "a single impurity" begin
        # the sizes and strengths the old sum dropped entirely
        for (H, n, V) in ((get_Hamiltonian("chain_1d", 1.0; L = 22, scale = 12.0), 5, 0.2),
                          (sq(11, 11; layout = :auto), 2^21 + 2^10 - 1, 0.3),
                          (sq(11, 11; layout = :binary), 2^21 + 2^10 - 1, 0.3))
            v = zeros(H.N); v[n + 1] = V
            TB.add_onsite!(H, v)
            @test el(H, n, (;), n, (;)) ≈ V rtol = 1e-9
            @test abs(el(H, n + 1, (;), n + 1, (;))) < 1e-12
        end
    end

    @testset "the compressed presets at 2^20 × 2^20" begin
        for (g, p, chis) in (("chern8", (V = 1.0, t = 1.0), (binary = 13, auto = 15)),
                             ("qc2dsquare", 1.0, (binary = 20, auto = 17)))
            Hx = TB._build_preset(g, p, 40, 2^40, nothing; Lx = 20, Ly = 20, _exact = true, scale = 12.0)
            cells = [(0, 0), (2^19 - 1, 2^19 - 1), (2^19, 2^19 - 1), (2^20 - 1, 2^19), (12345, 678)]
            ds = [(1, 0), (0, 1), (1, 1), (1, -1), (0, 0)]
            prs = [(lin(x, y, 2^20), lin(x + dx, y + dy, 2^20)) for (x, y) in cells, (dx, dy) in ds
                   if 0 <= x + dx < 2^20 && 0 <= y + dy < 2^20]
            ex = [el(Hx, n, (;), m, (;)) for (n, m) in prs]
            for lay in (:binary, :auto)
                H = get_Hamiltonian(g, p; L = 40, Lx = 20, scale = 12.0, layout = lay)
                @test maxlinkdim(H.mpo) <= chis[lay]      # the ranks: 13, 20 (binary), 15, 17
                @test maximum(abs.([el(H, n, (;), m, (;)) for (n, m) in prs] .- ex)) <= 1e-9 * maximum(abs.(ex))
            end
        end
    end

    # A given tol is judged on the whole site space (it was the longer side in 2D): at L = 8,
    # Lx = 4, tol = 0.003 lies above 0.3/2^8 and below 0.3/2^4, so each adder warns (a
    # regression to D along the longer side in one of them would not).
    @testset "a given tol warns on the whole site space ($lay)" for lay in (:auto, :binary)
        w = (:warn, r"whole site space")
        mk() = get_Hamiltonian("square_2d", 1.0; L = 8, Lx = 4, scale = 12.0, layout = lay)
        t = 0.003
        @test_logs w match_mode = :any TB.add_onsite!(mk(), 0.1; tol = t)
        @test_logs w match_mode = :any TB.add_hopping!(mk(), 0.2; nn = 2, tol = t)
        @test_logs w match_mode = :any TB.add_zeeman!(mk(), 0.1; tol = t)
        # (in the anti-mirror layout add_spin! extends H exactly: its cutoff is unused there)
        lay === :binary && @test_logs w match_mode = :any TB.add_spin!(mk(); cutoff = t)
        @test_logs w match_mode = :any (H = mk(); TB.add_spin!(H); TB.add_superconductivity!(H, 0.1; tol = t))
        @test_logs w match_mode = :any TB.add_nh_onsite!(mk(), 0.1im; tol = t)
        @test_logs min_level = Logging.Warn TB.add_onsite!(mk(), 0.1; tol = 1e-12)   # a safe tol: silent
    end
end

end # module TermSumElementTests
