# The momentum basis (0.3): a label k is the Bloch wave e^{+2πi k·r} of crystal momentum +k,
# in every transform (conjugate_by_qft, get_spect_k, get_bands, the anti-mirror layout's
# QFT_y ⊗ QFT_x), and get_bands transforms each axis separately in the binary order too.
# Up to 0.2 a label read the momentum −k, and the 2D bands of the binary order came from one
# QFT over the linear index n = ix + iy·2^Lx (kx and ky exchanged, plus a shear). The
# separable binary path is Tiago Antão's fix (APSOS shared copy, 5 Dec 2026).
#
# The references are dense: ⟨k|W|k⟩ with explicit Bloch waves, and A(k, ω) from the dense
# Chebyshev moments μ_n(k) = ⟨k|T_n(H̃)|k⟩ with the package's kernel weights. The models
# break k → −k (a complex hop along x) and kx ↔ ky (anisotropic hops), so the old labels
# fail the comparison.
using Test
using LinearAlgebra
using ITensors, ITensorMPS
using TensorBinding
const TBm = TensorBinding

# dense Bloch wave on the cell labels n = ix + iy·2^Lx (1D: Ly = 0)
function bloch(kx, ky, Lx, Ly)
    Nx, Ny = 2^Lx, 2^Ly
    v = zeros(ComplexF64, Nx * Ny)
    for iy in 0:Ny-1, ix in 0:Nx-1
        v[ix + iy * Nx + 1] = cispi(2 * (kx * ix / Nx + ky * iy / Ny))
    end
    return v ./ sqrt(Nx * Ny)
end

# A(k, ω) of a 2D model from the dense matrix (label order), with get_bands' weights
function dense_bands(Hd, scale, center, Ncheb, ω_resc, labels, Lx, Ly)
    _, W, denom, valid = TBm._kpm_energy_grid(Ncheb, ω_resc; kernel = :jackson)
    Ht = (Hd - center * I) / scale
    vs = [bloch(k & (2^Lx - 1), k >> Lx, Lx, Ly) for k in labels]
    μ = zeros(Ncheb, length(labels))
    T0, T1 = Matrix{ComplexF64}(I, size(Hd)...), Matrix{ComplexF64}(Ht)
    for n in 1:Ncheb
        Tn = n == 1 ? T0 : n == 2 ? T1 : (Tn2 = 2 * Ht * T1 - T0; T0 = T1; T1 = Tn2; Tn2)
        μ[n, :] = [real(v' * Tn * v) for v in vs]
    end
    A = zeros(length(ω_resc), length(labels))
    for iω in eachindex(ω_resc)
        valid[iω] || continue
        A[iω, :] = (W[:, iω]' * μ)' ./ denom[iω]
    end
    return A
end

# an anisotropic square lattice with a complex hop along x: ε(k) ≠ ε(−k), ε(kx, ky) ≠ ε(ky, kx)
function chiral_square(lay, Lx, Ly)
    H = get_Hamiltonian("square_2d", (t = 1.0,); L = Lx + Ly, Lx = Lx, Ly = Ly, layout = lay)
    add_hopping_2D!(H, (dx, dy, fs, ts) -> (dx, dy) == (1, 0) ? 0.5 * cis(0.7) :
                                           (dx, dy) == (0, 1) ? -0.4 + 0im : 0im;
                    Lx = Lx, Ly = Ly, nn = 1)
    H.scale = 5.0; H.center = 0.0
    return H
end

@testset "momentum basis: labels are Bloch waves of momentum +k" begin
    @testset "1D: conjugate_by_qft and get_spect_k" begin
        L = 4; N = 2^L
        H = get_Hamiltonian("chain_1d", 1.0; L = L, layout = :binary)
        add_hopping!(H, 0.5 * cis(0.7); nn = 1)          # complex hop: ε(k) ≠ ε(−k)
        Hd = TBm._mpo_dense_matrix(H.mpo)
        @test norm(Hd - Hd') < 1e-12
        ref = [real(bloch(k, 0, L, 0)' * Hd * bloch(k, 0, L, 0)) for k in 0:N-1]
        refm = [ref[mod(-k, N) + 1] for k in 0:N-1]
        @test maximum(abs.(ref .- refm)) > 0.3            # the model tells k from −k
        sk = real.(TBm.get_spect_k(H.mpo))
        @test maximum(abs.(sk .- ref)) < 1e-10
        # the k-diagonal of conjugate_by_qft, read LSB first
        Wk = TBm.conjugate_by_qft(H.mpo; tol = 1e-14, maxdim = 400)
        d = TBm.extract_diagonal_to_mps(Wk)
        @test maximum(abs(real(TBm._eval_diag_mps(d, k)) - ref[k + 1]) for k in 0:N-1) < 1e-10
    end

    @testset "2D get_bands: separable, +k, both site orders" begin
        Lx, Ly = 3, 3; Nx, Ny = 2^Lx, 2^Ly
        Ncheb = 24
        ω = range(-3.0, 3.0; length = 13)
        # labels that tell k from −k and kx from ky
        pts = [(0, 0), (1, 0), (Nx - 1, 0), (0, 1), (2, 1), (1, 2), (Nx - 2, Ny - 1), (3, 5)]
        kgroups = [[(ky << Lx) | kx] for (kx, ky) in pts]
        labels = [only(g) for g in kgroups]
        Ak = Dict{Symbol, Matrix{Float64}}()
        local ref
        for lay in (:binary, :auto)
            H = chiral_square(lay, Lx, Ly)
            Ak[lay] = get_bands(H, Ncheb, 2, ω; k_groups_override = kgroups,
                                tol = 1e-14, maxdim = 400, cutoff = 1e-14)
            if lay === :binary
                Hd = TBm.layout_matrix(H)
                @test norm(Hd - Hd') < 1e-12
                ref = dense_bands(Hd, H.scale, H.center, Ncheb, TBm._rescaled_energies(H, ω),
                                  labels, Lx, Ly)
                # the model tells k from −k and kx from ky
                flip = [[(mod(-ky, Ny) << Lx) | mod(-kx, Nx)] for (kx, ky) in pts]
                swap = [[(kx << Lx) | ky] for (kx, ky) in pts]
                @test maximum(abs.(dense_bands(Hd, H.scale, H.center, Ncheb,
                                               TBm._rescaled_energies(H, ω), only.(flip),
                                               Lx, Ly) .- ref)) > 0.05
                @test maximum(abs.(dense_bands(Hd, H.scale, H.center, Ncheb,
                                               TBm._rescaled_energies(H, ω), only.(swap),
                                               Lx, Ly) .- ref)) > 0.05
            end
        end
        @test maximum(abs.(Ak[:binary] .- ref)) < 1e-8
        @test maximum(abs.(Ak[:auto] .- ref)) < 1e-8

        # the GPU twin (binary path ported with the CPU one; the layout path shares the
        # CPU kernel), in double precision; skipped without a functional CUDA.jl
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
            for lay in (:binary, :auto)
                Ag = TBm.get_bands_gpu(chiral_square(lay, Lx, Ly), Ncheb, ω;
                                       k_groups_override = kgroups, tol = 1e-14,
                                       maxdim = 400, cutoff = 1e-14, type = ComplexF64)
                @test maximum(abs.(Ag .- ref)) < 1e-8
            end
        end
    end

    @testset "2D: the readout index and the Lx of H" begin
        @test TBm._bands_readout_index(5, 1, 0, 0) == 5
        # label (ky << Lx) | kx is read at (kx << Ly) | ky
        @test TBm._bands_readout_index((3 << 2) | 1, 2, 2, 3) == (1 << 3) | 3
        @test_throws ArgumentError TBm._bands_qft_mpos(siteinds("Qubit", 4), 2, 4)
    end
end
