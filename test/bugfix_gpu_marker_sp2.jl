# `chern_marker_gpu(H; method = :sp2, fermi)` starts SP2 from the unshifted guess (0.3.2), as the
# CPU does: SP2 fixes the filling through Nel and needs a start in [0, 1], which the guess
# shifted to `fermi` leaves: at fermi = ±0.8 scale it stopped with "the spectrum left [0, 1]".
# Needs CUDA.jl.
module GPUMarkerSP2Tests

using Test, TensorBinding, ITensors, ITensorMPS
const TB = TensorBinding

const HAS_GPU = Base.find_package("CUDA") !== nothing && try
    @eval using CUDA
    Base.invokelatest(() -> CUDA.functional())
catch
    false
end

@testset "chern_marker_gpu: SP2 ignores fermi" begin
    if !HAS_GPU
        @test_skip "CUDA.jl not functional"
    else
        xf(i, _) = Float64(i % 4); yf(i, _) = Float64(i ÷ 4)
        H() = get_Hamiltonian("chern8", (V = 1.0, t = 1.0); L = 4, scale = 5.0, layout = :binary)
        kw = (; method = :sp2, Nel = 7, maxdim = 64, cutoff = 1e-10, dtype = ComplexF64)
        vals(C) = [C(uc) for uc in (2, 7)]
        ref = vals(TB.chern_marker_gpu(H(), xf, yf; kw...))
        for fermi in (4.0, -4.0)
            @test vals(TB.chern_marker_gpu(H(), xf, yf; kw..., fermi)) ≈ ref rtol = 1e-8
        end
    end
end

end # module
