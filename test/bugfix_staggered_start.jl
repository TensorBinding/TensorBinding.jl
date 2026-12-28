# staggered_magnetic_initial, and with it scf_magnetic_hubbard and get_scf(…, :magnetic) without
# initial densities, stopped with a DimensionMismatch on a Hamiltonian with a sublattice or layer
# factor (0.3.2). The magnetic loops filled half as many states as there are unit cells: a quarter
# filling with two sites in the cell.
module StaggeredStartTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

# the values of an MPS on the sites of H, in the order of the label matrix
values_(H, ψ) = real(diag(TB._label_matrix(TB.TBHamiltonian(H; mpo = TB.mps_to_diagonal_mpo(ψ, H.sites)))))
signs(H) = ((up, dn) = TB.staggered_magnetic_initial(H; amplitude = 0.5, background = 0.0);
            u = 2values_(H, up); @assert u ≈ -2values_(H, dn); u)
# Σ_ij s_i |H_ij| s_j / Σ_ij |H_ij| over the bonds: −1 when every bond joins opposite spins
bonds(H) = (h = abs.(TB._label_matrix(H)); h[diagind(h)] .= 0; s = signs(H); dot(s, h * s) / sum(h))

@testset "opposite spins on every bond, layout $layout" for layout in (:binary, :auto)
    for name in ("honeycomb", "lieb", "dice")
        H = get_Hamiltonian(name, 1.0; L = 4, Lx = 2, layout)
        @test bonds(H) ≈ -1 atol = 1e-6
        s = signs(H); n = length(s) ÷ 16
        @test sort(s) ≈ sort(repeat([1.0; fill(-1.0, n - 1)], 16)) atol = 1e-10     # one up in each cell
    end
    s = signs(get_Hamiltonian("kagome", 1.0; L = 2, Lx = 1, layout))        # frustrated: one up, two down
    @test sort(s) ≈ [fill(-1.0, 8); fill(1.0, 4)] atol = 1e-10
    for stacking in (:AA, :Bernal), sublattice in (true, false)
        H = TB.bilayer_hamiltonian(:honeycomb, 2, 2; stacking, sublattice, t_inter = 0.3, layout)
        sublattice && @test bonds(H) ≈ -1 atol = 1e-6
        # without a sublattice factor the pattern in a layer is (−1)^n; the interlayer bonds
        V = TB.bilayer_hamiltonian(:honeycomb, 2, 2; stacking, sublattice, t_intra = 0.0, t_inter = 0.3, layout)
        h = abs.(TB._label_matrix(V)); s = signs(H)
        @test dot(s, h * s) / sum(h) ≈ -1 atol = 1e-6
    end
    H = TB.multilayer_hamiltonian(:square, 1, 2, 3; t_inter = 0.3, layout)       # three layers alternate
    @test signs(H) ≈ kron([1, -1, 1], [(-1)^n for n in 0:7]) atol = 1e-10
end

# an interlayer coupling V = t(1 + K), K the cyclic shift by one site, joins as many equal as opposite
# signs: rounding decided, and differently in the two layouts
@testset "a tie between the layers, layout $layout" for layout in (:binary, :auto)
    H = TB.bilayer_hamiltonian(:square, 5, 1; t_inter = 0.7, layout = :binary)
    l, pos = TB.aux_index(H, :layer), TB.position_sites(H)
    K(d) = 0.7 * TB.shift_mpo(pos, d; cyclic = true)
    V = TB._dsum(TB.prepend_layer_hopping(K(1), l, 1, 2), TB.prepend_layer_hopping(K(-1), l, 2, 1))
    H = TB.TBHamiltonian(H; mpo = TB._sum_terms(H.mpo, V; cutoff = 1e-24))
    s = signs(layout === :binary ? H : TB.to_layout(H, layout))
    @test s ≈ kron([1, -1], [(-1)^n for n in 0:63]) atol = 1e-10
end

@testset "the profile of a single layer is the one of before" begin
    H = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :binary)
    @test signs(H) ≈ [(-1.0)^n for n in 0:15] atol = 1e-10
    B = TB.bilayer_hamiltonian(:square, 2, 2; t_inter = 0.3, layout = :binary)      # [layer, pos…]
    @test signs(B) ≈ [signs(H); -signs(H)] atol = 1e-10
end

# the loop of scf_magnetic_hubbard on dense matrices at half filling, from the staggered start
function dense_loop(h, U, s; iters, mix = 0.4)
    n = length(s); up, dn = 0.5 .+ 0.05s, 0.5 .- 0.05s
    fill_half(M) = (v = eigen(Hermitian(M)).vectors[:, 1:n÷2]; vec(sum(abs2, v; dims = 2)))
    for _ in 1:iters
        a, b = fill_half(h + U * Diagonal(dn .- 0.5)), fill_half(h + U * Diagonal(up .- 0.5))
        up, dn = mix * a + (1 - mix) * up, mix * b + (1 - mix) * dn
    end
    return up, dn
end

@testset "the Néel state of the honeycomb Hubbard model, layout $layout" for layout in (:binary, :auto)
    H = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, layout); add_spin!(H)
    r = get_scf(H, 5.0, :magnetic; scale = 8.0, maxiters = 12, tol = 1e-12, maxdim = 100,
                cutoff = 1e-12, purif_tol = 1e-8, verbose = false)
    h = TB._split_spin_channels(H)[1]; s = signs(h)
    up, dn = dense_loop(TB._label_matrix(h), 5.0, s; iters = 12)
    @test values_(h, r.rho_up) ≈ up atol = 1e-5
    @test values_(h, r.rho_dn) ≈ dn atol = 1e-5
    @test minimum((up - dn) .* s) > 0.7                                   # up on A, down on B
end

@testset "the default filling of the magnetic loops" begin
    chain = get_Hamiltonian("chain_1d", 1.0; L = 3); kagome = get_Hamiltonian("kagome", 1.0; L = 2, Lx = 1)
    @test TB._half_filling_per_spin(chain) == 4 == chain.N ÷ 2
    @test TB._half_filling_per_spin(kagome) == 6
    add_spin!(chain); add_spin!(kagome)
    @test TB._half_filling_per_spin(chain) == 4
    @test TB._half_filling_per_spin(kagome) == 6
end

@testset "a BdG Hamiltonian is refused" begin
    H = get_Hamiltonian("chain_1d", 1.0; L = 3); add_superconductivity!(H, 0.2)
    @test_throws ArgumentError TB.staggered_magnetic_initial(H)
end

end # module
