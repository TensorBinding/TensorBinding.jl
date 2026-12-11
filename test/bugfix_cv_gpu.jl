using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Test

# get_correction_vector on a GPU operator and probe: the norm estimate of its residual
# check (_opnorm_estimate, solvers/Krylov.jl) drew its random state on the CPU and applied
# the GPU MPO to it, a MethodError (reported from a MottExcitons session, 4 Dec). The state
# is now built where the operator lives. Against the CPU result on the chain of
# test/correction_vector.jl; the CPU path is unchanged. Needs a functional CUDA.jl, skipped
# without one.
@testset "correction vector on GPU inputs" begin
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
        H = TB.get_Hamiltonian("chain_1d", 1.0; L = 6)
        v = zeros(64); v[20] = -2.0
        TB.add_onsite!(H, v; tol = 1e-14)
        b = TB.probe_state(H, 20)
        # a band frequency, and the bound level below the band at a small η
        for (T, ω, η, rtol) in ((ComplexF64, 0.3, 0.05, 1e-10), (ComplexF64, -2.8, 1e-3, 1e-10),
                                (ComplexF32, 0.3, 0.05, 1e-5))
            rc = TB.get_correction_vector(H.mpo, b, ω; eta = η)
            rg = TB.get_correction_vector(TB._to_gpu(H.mpo, T), TB._to_gpu(b, T), ω; eta = η)
            @test rg.converged
            @test rg.G ≈ rc.G rtol = rtol
            @test !(TB.NDTensors.unwrap_array_type(rg.x[1]) <: Array)   # x stays on the device
            # a 32-bit operator is solved in ComplexF64 (documented in get_correction_vector)
            @test all(j -> eltype(rg.x[j]) === ComplexF64, eachindex(rg.x))
        end
        # the norm estimate itself: the same on both devices (ComplexF64)
        est_c = TB._opnorm_estimate(H.mpo, H.sites)
        est_g = TB._opnorm_estimate(TB._to_gpu(H.mpo, ComplexF64), H.sites)
        @test est_g ≈ est_c rtol = 1e-10
    end
end
