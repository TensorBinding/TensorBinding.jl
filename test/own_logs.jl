# The log tests (`@test_logs`, `Test.collect_test_logs`) of this suite without the deprecation
# warnings that the dependencies raise. runtests.jl includes it once, before the tests.
#
# Pkg.test turns deprecation warnings on, and a strict `@test_logs` (the default) fails on any
# record it does not expect, so a dependency that calls what a new Julia deprecates fails our
# checks of what TensorBinding logs, the checks of silence above all: Julia 1.14 deprecates
# `convert(::Type{T}, Q::AbstractQ)`, which NDTensors 0.4.35 calls in every QR. A deprecated
# call made by TensorBinding itself or by a test is still recorded.
module OwnLogs

using Logging, Test

struct OwnLogger{L<:AbstractLogger} <: AbstractLogger
    logger::L
end

_is_ours(m) = !(m isa Module) || nameof(Base.moduleroot(m)) in (:TensorBinding, :Main, :Base, :Core)

Logging.min_enabled_level(l::OwnLogger) = Logging.min_enabled_level(l.logger)
Logging.catch_exceptions(l::OwnLogger) = Logging.catch_exceptions(l.logger)
Logging.shouldlog(l::OwnLogger, level, _module, group, id) =
    (group !== :depwarn || _is_ours(_module)) && Logging.shouldlog(l.logger, level, _module, group, id)
Logging.handle_message(l::OwnLogger, args...; kwargs...) =
    Logging.handle_message(l.logger, args...; kwargs...)

# `@test_logs` collects through `collect_test_logs(f; kwargs...)`: this method, for f a
# Function, calls Test's own with f run under the filter.
Test.collect_test_logs(f::Function; kwargs...) =
    invoke(Test.collect_test_logs, Tuple{Any}, () -> with_logger(f, OwnLogger(current_logger()));
           kwargs...)

end # module

@testset "own_logs.jl: only the dependencies' deprecation warnings are dropped" begin
    warn_as(m, group) = Base.CoreLogging.@logmsg(Base.CoreLogging.Warn, "from $m", _module = m,
                                                 _group = group, _id = gensym())
    @test_logs warn_as(ITensors.NDTensors, :depwarn)                                     # dropped
    @test_logs (:warn, "from TensorBinding") warn_as(TensorBinding, :depwarn)   # kept
    @test_logs (:warn, "from Main") warn_as(Main, :depwarn)
    @test_logs (:warn, "from NDTensors") warn_as(ITensors.NDTensors, :other)             # not a deprecation
    @test length(first(Test.collect_test_logs(() -> warn_as(ITensors.NDTensors, :depwarn)))) == 0
    @test last(Test.collect_test_logs(() -> 7)) == 7
end
