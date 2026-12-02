# The RPA in the anti-mirror layout (layout plan, phase A3): the bubble Π₀ and the magnon
# bubble against the binary ones in label order, the Dyson χ and one column of it, and the
# q-readout of the Wynn series against the dense 2D Fourier transform of the binary bubble
# (true (k_x, k_y), where the binary order's readout runs one QFT over the linear index).
# Tight cutoffs; whole outputs compared in relative Frobenius norm (LAYOUT_PLAN §9.5).
module LayoutRPATests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra
const TB = TensorBinding
using TensorBinding: get_Hamiltonian, add_onsite!, add_zeeman!, get_bubble_mpo

const BKW = (; Ncheb = 60, maxdim = 400, cutoff = 1e-14, purify_maxdim = 400,
             purify_maxiters = 80, purify_tol = 1e-10, η = 0.1)
relerr(a, b) = norm(a - b) / norm(b)
labmat(H, W) = TB._label_matrix(H, W)

function square(L = 4, Lx = 2)
    Hb = get_Hamiltonian("square_2d", 1.0; L, Lx)
    Hb.scale, Hb.center = 4.5, 0.0
    return Hb, TB.to_layout(Hb, :auto)
end

@testset "RPA in the anti-mirror layout" begin

ω = 0.7
Hb, Hl = square()
Πb = get_bubble_mpo(Hb, Hb, ω; ϵF = 0.3, BKW...)
Πl = get_bubble_mpo(Hl, Hl, ω; ϵF = 0.3, BKW...)

@testset "bubble Π₀" begin
    @test TB._chain_sites(Πl) == Hl.sites
    @test relerr(labmat(Hl, Πl), labmat(Hb, Πb)) < 1e-5
end

@testset "Dyson χ and one column" begin
    U = 0.8
    Vb, Vl = U * MPO(Hb.sites, "Id"), U * MPO(Hl.sites, "Id")
    kw = (; ϵF = 0.3, rpa_cutoff = 1e-12, BKW...)
    χb = TB.get_rpa_susceptibility(Hb, Vb, ω; kw...)
    χl = TB.get_rpa_susceptibility(Hl, Vl, ω; kw...)
    @test relerr(labmat(Hl, TB.custom_mpo(χl, Hl.sites)), labmat(Hb, TB.custom_mpo(χb, Hb.sites))) < 1e-5
    # the column index is the binary label (cell 6 here): the same column in both
    cb = TB.get_rpa_susceptibility_column(Hb, Vb, ω, 7; fermi = 0.3, BKW...)
    cl = TB.get_rpa_susceptibility_column(Hl, Vl, ω, 7; fermi = 0.3, BKW...)
    vb = TB._label_vector(cb, getfield(Hb, :aux), TB._position_bits(Hb))
    vl = TB._label_vector(cl, getfield(Hl, :aux), TB._position_bits(Hl))
    @test relerr(vl, vb) < 1e-5
end

@testset "Wynn q-readout: true (k_x, k_y)" begin
    V = 0.5 * MPO(Hl.sites, "Id")
    cp, _ = TB.get_rpa_susceptibility_wynn(Hl, V, [ω]; K_max = 2, ϵF = 0.3, BKW...)
    # the first partial sum is −Im of the k-space diagonal of Π₀: against the dense 2D DFT,
    # rows k = k_x + k_y·2^Lx, columns the cell label r = x + y·2^Lx
    Nx, Ny = 2^Hb.Lx, 2^(Hb.L - Hb.Lx)
    N = Nx * Ny
    F = [cis(2π * ((k % Nx) * (r % Nx) / Nx + (k ÷ Nx) * (r ÷ Nx) / Ny)) / sqrt(N)
         for k in 0:N-1, r in 0:N-1]
    want = -imag.(diag(F * labmat(Hb, Πb) * F'))       # Π₀(k) = Π₀(−k) here: the sign of F is moot
    @test cp[1, 1, :] ≈ want rtol = 1e-5 atol = 1e-8
    # a bare bubble list on the layout's sites is refused by the linear-index readout
    @test_throws ArgumentError TB.rpa_wynn_from_bubbles([Πl], V; K_max = 2)
end

@testset "cheb2d bubbles: MPO and k-space diagonal" begin
    ckw = (; Ncheb = 12, maxdim = 400, cutoff = 1e-14, ϵF = 0.3, purify_maxdim = 400,
           purify_maxiters = 80, purify_tol = 1e-10, η = 0.1)
    Cb = only(TB.get_bubble_mpo_cheb2d(Hb, Hb, [ω]; ckw...))
    Cl = only(TB.get_bubble_mpo_cheb2d(Hl, Hl, [ω]; ckw...))
    Mb = labmat(Hb, Cb)                        # (the cheb2d MPO bubbles return on H1.sites)
    @test relerr(labmat(Hl, Cl), Mb) < 1e-5
    # the k-space diagonal at the true (k_x, k_y): the dense 2D DFT of the binary bubble
    dl = only(TB.get_bubble_diag_cheb2d(Hl, Hl, [ω]; ckw..., qft_tol = 1e-14, qft_maxdim = 400))
    Nx, Ny = 2^Hb.Lx, 2^(Hb.L - Hb.Lx)
    N = Nx * Ny
    F = [cis(2π * ((k % Nx) * (r % Nx) / Nx + (k ÷ Nx) * (r ÷ Nx) / Ny)) / sqrt(N)
         for k in 0:N-1, r in 0:N-1]
    @test relerr(TB.layout_kspace_vector(Hl, dl), diag(F * Mb * F')) < 1e-5
end

@testset "magnon bubble (spin blocks of the register)" begin
    Sb = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2)
    add_zeeman!(Sb, 0.4; direction = :z)
    Sb.scale, Sb.center = 4.5, 0.0
    Sl = TB.to_layout(Sb, :auto)
    Mb = TB.get_magnon_bubble(Sb, ω; ϵF = 0.3, BKW...)
    Ml = TB.get_magnon_bubble(Sl, ω; ϵF = 0.3, BKW...)
    Hub, _ = TB._split_spin_channels(Sb)
    Hul, _ = TB._split_spin_channels(Sl)
    @test relerr(labmat(Hul, Ml), labmat(Hub, Mb)) < 1e-5
end

end # testset

end # module LayoutRPATests
