# Generator for test/data/dynamics_golden.jl, the pinned ("golden") outputs of
# the dynamics area, checked by test/golden_dynamics.jl.
#
# Reference: the golden data was first generated from commit 1a5548b ("Run the
# third-round audit regression tests from runtests.jl", branch Anouar), before
# Tier 1 of the code-organisation refactor (docs/dev/REORGANISATION_TODO.md). It
# pins what the code computes there, remaining bugs included. The 2026-09 bug pass
# regenerated the cases its fixes moved (87f6562: fix_sites, the one-site MPS;
# ead1d66: Haydock; a64b949: the TwoParticle cases).
#
# The cases themselves (inputs, seeds and which outputs are recorded) live in
# DynamicsGoldenRunner in test/golden_dynamics.jl, so that the test and this
# generator run exactly the same code. This script runs every case once, in one
# Julia process, and writes the results as plain Julia literals.
#
# Line 4 of the data file records the git tree hash of the working-tree src/,
# i.e. the src/ that the regenerating commit will contain. It does not move when
# only tests or docs change, so such a rerun reproduces the file byte for byte
# (floating-point results are written with `repr`, which round-trips exactly) up
# to rounding: the rerun for 8d4eb10 also moved the three krylov_green cases by up
# to 5e-14, although src/solvers/Krylov.jl had not changed. A change that moves a few
# cases should therefore rerun only those, keeping the stored entries of all others,
# so that the data diff shows only the cases the change moves:
#
#     ... generate_dynamics_golden.jl --only tdvp_evolve_normalized,evolve_with_tdvp_raw
#
# The header of the data file then keeps the previous generation lines and records
# the tree of the partial rerun and the cases it reran (as generate_gpu_golden.jl).
#
# Regenerate ONLY when a behaviour change is intentional. Do it in the same
# commit as the change, review the diff of dynamics_golden.jl case by case, and
# record the change in the changelog. A refactor that is meant to leave outputs
# alone must pass test/golden_dynamics.jl against the existing data unchanged.
#
# How to run, from the repository root with the package environment:
#
#     JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia --project=. test/data/generate_dynamics_golden.jl
#
# The script reloads the file it wrote, checks that every entry round-trips
# exactly (values and element types), and replays the test against it.

using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Test, Random

const DYNAMICS_GOLDEN_GENERATOR = true
include(joinpath(@__DIR__, "..", "golden_dynamics.jl"))   # loads DynamicsGoldenRunner only

const R = DynamicsGoldenRunner

# TB_GOLDEN_LAYOUT=auto writes the data of the :auto site layout instead (B0 step 6),
# dynamics_auto_golden.jl, every case run with the builders' default at :auto. A case that throws
# there is pinned as throwing whatever its exception type: its fixture may read the binary
# order. The :binary data (the default) is generated as before.
const GOLDEN_LAYOUT = Symbol(get(ENV, "TB_GOLDEN_LAYOUT", "binary"))
R.set_layout!(GOLDEN_LAYOUT)

const OUTFILE = joinpath(@__DIR__, GOLDEN_LAYOUT === :auto ? "dynamics_auto_golden.jl" : "dynamics_golden.jl")

# `--only name1,name2,…`: rerun these cases, keep the stored entries of the others.
# (`--only=name1,…` works too.) Any other argument is an error, so that a mistyped option
# cannot fall back to a full regeneration.
const ONLY = let args = copy(ARGS), only = nothing
    i = findfirst(a -> a == "--only" || startswith(a, "--only="), args)
    if i !== nothing
        bare = args[i] == "--only"
        val  = bare ? (i < length(args) ? args[i + 1] : "") : args[i][8:end]
        isempty(val) && error("--only needs a comma-separated list of case names")
        only = Set(String.(split(val, ',')))
        deleteat!(args, bare ? (i:i + 1) : (i:i))
    end
    isempty(args) || error("unknown argument(s): ", join(args, " "),
                           " (the only option is --only name1,name2,...)")
    only
end

# An exception of one of these types means the case itself is malformed (a
# misspelt keyword, a wrong argument type), not a behaviour worth pinning.
const GENERATOR_BUGS = (MethodError, UndefVarError, UndefKeywordError, TypeError)

function evaluate(cases)
    names = [c.name for c in cases]
    allunique(names) || error("duplicate case names: $(unique(filter(n -> count(==(n), names) > 1, names)))")
    entries = NamedTuple[]
    notes = String[]
    for case in cases
        timed = @timed R.run_case(case)
        value, err = timed.value
        if err !== nothing
            GOLDEN_LAYOUT === :binary && any(T -> err isa T, GENERATOR_BUGS) && throw(err)
            push!(notes, "throws $(typeof(err)): $(case.name) -- $(first(sprint(showerror, err), 120))")
            push!(entries, (; name = case.name, group = case.group, seed = case.seed,
                            throws = typeof(err), expected = (; message_prefix = R.message_prefix(err))))
        else
            value isa NamedTuple || error("case $(case.name) returned a $(typeof(value)), not a NamedTuple")
            push!(entries, (; name = case.name, group = case.group, seed = case.seed,
                            throws = nothing, expected = value))
        end
        println(rpad(case.name, 56), lpad(string(round(timed.time; digits=2)), 8), " s  (compile ",
                round(timed.compile_time; digits=2), " s)")
    end
    return entries, notes
end

# The git tree hash of the working-tree src/, computed through a throwaway index.
# Data are regenerated in the same commit as the behaviour change, so this is the
# src/ of that commit; a commit id could not be recorded inside its own commit.
function src_info()
    index = tempname()
    try
        repo = normpath(joinpath(@__DIR__, "..", ".."))
        tree = withenv("GIT_INDEX_FILE" => index) do
            run(`git -C $repo read-tree HEAD`)
            run(`git -C $repo add -A -- src`)
            readchomp(`git -C $repo write-tree --prefix=src/`)
        end
        return "src/ tree $(first(tree, 12))"
    catch
        return "an unknown src/ tree (not a git checkout)"
    finally
        rm(index; force=true)
    end
end

# The generation lines of the data file at `path` (line 4 up to the "Regenerate only" note),
# which a partial rerun keeps. Files written before --only existed carry the note at the end
# of their "with Julia" line, which is cut there.
function generation_lines(path)
    lines = readlines(path)
    stop = findfirst(l -> occursin("Regenerate only", l), lines)
    stop === nothing && error("$path: no \"Regenerate only\" line in the header")
    head = lines[4:stop]
    tail = rstrip(first(split(head[end], " Regenerate only")))
    return tail == "#" ? head[1:end-1] : [head[1:end-1]; tail]
end

function write_golden(path, entries; header = nothing)
    source = src_info()
    open(path, "w") do io
        println(io, "# AUTO-GENERATED by test/data/generate_dynamics_golden.jl -- do not edit by hand.")
        println(io, "#")
        println(io, "# Pinned outputs of the dynamics area, checked by test/golden_dynamics.jl.")
        if header === nothing
            println(io, "# Generated from $source")
            GOLDEN_LAYOUT === :auto && println(io, "# In the :auto site layout (TB_GOLDEN_LAYOUT=auto: every case run with the builders' default at :auto).")
            println(io, "# with Julia $VERSION.")
        else
            # a partial rerun (--only): the previous generation lines, then this rerun
            foreach(l -> println(io, l), header)
            println(io, "# Rerun with --only from $source with Julia $VERSION:")
            println(io, "# ", join(sort!(collect(ONLY)), ", "), ".")
        end
        println(io, "# Regenerate only for an intentional behaviour change; see the generator's header.")
        println(io, "#")
        println(io, "# Each entry is (name, group, seed, throws, expected): the case of that name in")
        println(io, "# DynamicsGoldenRunner.CASES is run after Random.seed!(seed); `throws` is the")
        println(io, "# exception type a failing case must still raise (otherwise `nothing`), and")
        println(io, "# `expected` holds every recorded output or, for a throwing case, the first")
        println(io, "# $(R.MESSAGE_PREFIX_CHARS) characters of its message (`message_prefix`, `nothing` when the")
        println(io, "# exception has no message).")
        println(io, "#")
        println(io, "# $(length(entries)) cases, $(count(e -> e.throws !== nothing, entries)) of them pinned as throwing.")
        println(io)
        println(io, "DYNAMICS_GOLDEN_CASES = Any[]")
        for e in entries
            println(io)
            println(io, "push!(DYNAMICS_GOLDEN_CASES, (name = ", repr(e.name), ", group = ", repr(e.group),
                    ", seed = ", repr(e.seed), ", throws = ", repr(e.throws), ",")
            println(io, "    expected = ", repr(e.expected), "))")
        end
        println(io)
        println(io, "DYNAMICS_GOLDEN_CASES")
    end
end

# Exact equality including element types at every nesting level.
function same(a, b)
    typeof(a) == typeof(b) || return false
    a isa NamedTuple && return keys(a) == keys(b) && all(k -> same(a[k], b[k]), keys(a))
    a isa AbstractArray && return size(a) == size(b) && all(i -> same(a[i], b[i]), eachindex(a, b))
    return isequal(a, b)
end

t_start = time()
if ONLY === nothing
    entries, notes = evaluate(R.CASES)
    foreach(println, notes)
    write_golden(OUTFILE, entries)
else
    names = [c.name for c in R.CASES]
    unknown = setdiff(ONLY, names)
    isempty(unknown) || error("--only: no such case(s): ", join(sort!(collect(unknown)), ", "))
    header = generation_lines(OUTFILE)
    stored = Dict(e.name => e for e in include(OUTFILE))
    missing_names = setdiff(setdiff(names, ONLY), keys(stored))
    isempty(missing_names) || error("--only: no stored entry for ", join(missing_names, ", "),
                                    "; rerun those cases too, or run without --only")
    fresh, notes = evaluate([c for c in R.CASES if c.name in ONLY])
    foreach(println, notes)
    rerun = Dict(e.name => e for e in fresh)
    entries = [c.name in ONLY ? rerun[c.name] : stored[c.name] for c in R.CASES]
    write_golden(OUTFILE, entries; header = header)
end

loaded = include(OUTFILE)
length(loaded) == length(entries) || error("round trip: $(length(loaded)) entries read back, $(length(entries)) written")
for (a, b) in zip(loaded, entries)
    (a.name == b.name && a.seed == b.seed && a.throws === b.throws && same(a.expected, b.expected)) ||
        error("round trip failed for case $(b.name)")
end

println("Wrote $(length(entries)) cases to $OUTFILE ($(filesize(OUTFILE)) bytes) in $(round(time() - t_start; digits=1)) s")
for g in R.groups()
    println("  ", rpad(g, 14), count(e -> e.group == g, entries))
end
length(entries) == R.EXPECTED_CASE_COUNT ||
    @warn "The case count differs from EXPECTED_CASE_COUNT in test/golden_dynamics.jl. " *
          "If the change is intended, update it in the same commit." got = length(entries) expected = R.EXPECTED_CASE_COUNT

# Replay the test against the file just written (same process, so it also
# checks that every case is deterministic under its seed).
R.run_tests(loaded)
