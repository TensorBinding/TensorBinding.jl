# Generator for test/data/scftopo_golden.jl, the pinned ("golden") outputs of the SCF,
# superconductivity, purification and topology code and of the TBSystem mutators,
# checked by test/golden_scftopo.jl.
#
# Reference: generated from commit 1a5548b ("Run the third-round audit regression
# tests from runtests.jl", branch Anouar), before the Tier 1 code reorganisation
# (docs/dev/REORGANISATION_TODO.md). The data pins what the code does at that commit,
# remaining bugs included. The 11 cases that use the KPM density (get_density(:kpm),
# _get_projector(:KPM), get_C(:KPM), the SCF runs with density_method :kpm/:chebyshev)
# were regenerated in the merge of release-0.1.1 into Anouar, which made
# get_density_from_Tn the occupied-state projector; every other entry kept its values
# (the get_W(:KPM) cases too: the winding marker is symmetric under P <-> 1 - P).
# The 2026-09 bug pass regenerated, each in the commit of its fix:
# topology/get_C/hofstadter_sp2_flat (its "custom" Hofstadter build was a wrong QTCI MPO
# for that seed); the 11 Chern-marker cases (real local markers), the SP2 cases (no
# runaway to NaN, half the states as the default Nel), the four add_superconductivity!
# scale fields, and the two density-cache cases (the cache answers only its own method).
# The get_W/KPM_flat and KPM_quenched entries move at the 1e-11 level from one
# regeneration to the next; they are kept at their old values. The 0.2.1 fix of
# add_onsite! on spinful Hamiltonians regenerated tbsystem/add_onsite!/spinful, which
# had pinned the v0.2.0 error; its new entry was spliced into the stored file, every
# other entry kept, and the data header says so (`--only` does this since 0.3).
#
# The cases themselves are defined in test/golden_scftopo.jl (module ScftopoGolden),
# which this script includes with SCFTOPO_GOLDEN_GENERATOR defined so that only the
# module is loaded. Each case is run in a fixed order with the global RNG seeded from
# its name; its value (MPOs/MPSs reduced to dense matrices/vectors) or the exception
# it throws is written with `repr`, which round-trips Float64/ComplexF64 exactly.
#
# Line 4 of the data file records the git tree hash of the working-tree src/, i.e.
# the src/ that the regenerating commit will contain.
#
# Regenerate ONLY when a behaviour change is intentional. Do it in the same commit as
# the change, review the diff of scftopo_golden.jl case by case, and record the change
# in the changelog. A refactor that is meant to leave outputs alone must pass
# test/golden_scftopo.jl against the existing data unchanged.
#
# How to run, from the repository root with the package environment:
#
#     JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia --project=. test/data/generate_scftopo_golden.jl
#
# The script reloads the file it wrote and checks that every entry round-trips with
# identical values and leaf types.

using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Test, Random

const SCFTOPO_GOLDEN_GENERATOR = true
include(joinpath(@__DIR__, "..", "golden_scftopo.jl"))   # loads ScftopoGolden only
const G = ScftopoGolden

# TB_GOLDEN_LAYOUT=auto writes the data of the :auto site layout instead (B0 step 6),
# scftopo_auto_golden.jl, every case run with the builders' default at :auto. A case that throws
# there is pinned as throwing whatever its exception type: its fixture may read the binary
# order. The :binary data (the default) is generated as before.
const GOLDEN_LAYOUT = Symbol(get(ENV, "TB_GOLDEN_LAYOUT", "binary"))
G.set_layout!(GOLDEN_LAYOUT)


const OUTFILE = joinpath(@__DIR__, GOLDEN_LAYOUT === :auto ? "scftopo_auto_golden.jl" : "scftopo_golden.jl")

# `--only name1,name2,…` (or `--only=…`): rerun these cases and splice their entries into
# the stored file, every other entry kept as stored (the get_W/KPM entries move at the
# 1e-11 level from one full regeneration to the next); the data header names them.
const ONLY = let args = copy(ARGS), only = nothing
    i = findfirst(a -> a == "--only" || startswith(a, "--only="), args)
    if i !== nothing
        bare = args[i] == "--only"
        val = bare ? (i < length(args) ? args[i + 1] : error("--only needs a list of case names")) :
                     split(args[i], '=', limit = 2)[2]
        only = Set(String.(split(val, ',')))
        deleteat!(args, bare ? (i:i + 1) : (i:i))
    end
    isempty(args) || error("unknown argument(s): ", join(args, " "),
                           " (the only option is --only name1,name2,...)")
    only
end


# The git tree hash of the working-tree src/, computed through a throwaway index.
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
        rm(index; force = true)
    end
end

function evaluate(cases)
    entries = []
    for (name, f) in cases
        t = @elapsed r = G.run_case(name, f)
        push!(entries, (; name, throws = r.throws, expected = r.expected))
        status = r.throws === nothing ? "value" : "throws $(r.throws): $(r.expected.message_prefix)"
        println(rpad(name, 72), lpad(string(round(t; digits = 2)), 7), " s  ", status)
    end
    return entries
end

function write_golden(path, entries)
    source = src_info()
    # --only keeps the stored header's provenance: its "Generated from" line and every
    # "# Rerun" line of earlier reruns, the new rerun appended (until 0.3 each rerun replaced them)
    generated, history = "# Generated from $source", String[]
    if ONLY !== nothing && isfile(path)
        for l in Iterators.takewhile(l -> !startswith(l, "SCFTOPO_GOLDEN_CASES"), eachline(path))
            startswith(l, "# Generated from") && (generated = l)
            startswith(l, "# Rerun") && push!(history, l)
        end
        push!(history, string("# Rerun with --only from $source: ", join(sort!(collect(ONLY)), ", "),
                              "; every other entry kept as stored."))
    end
    open(path, "w") do io
        println(io, "# AUTO-GENERATED by test/data/generate_scftopo_golden.jl -- do not edit by hand.")
        println(io, "#")
        println(io, "# Pinned outputs of SCF/Supercond/Purification/Topology and the TBSystem mutators.")
        println(io, generated)
        GOLDEN_LAYOUT === :auto && println(io, "# In the :auto site layout (TB_GOLDEN_LAYOUT=auto: every case run with the builders' default at :auto).")
        println(io, "# with Julia $VERSION. Regenerate only for an intentional behaviour change;")
        println(io, "# see the generator's header.")
        foreach(l -> println(io, l), history)
        println(io, "#")
        println(io, "# Each entry is (name, throws, expected): `name` selects a case of")
        println(io, "# ScftopoGolden.CASES (test/golden_scftopo.jl); `throws` is the name of the")
        println(io, "# exception type a failing case must still raise (otherwise `nothing`); `expected`")
        println(io, "# is the case's value, or for a throwing case the first $(G.MESSAGE_PREFIX_CHARS) characters of")
        println(io, "# its message (`message_prefix`, `nothing` when the exception has no message).")
        println(io, "#")
        println(io, "# $(length(entries)) cases, $(count(e -> e.throws !== nothing, entries)) of them pinned as throwing.")
        println(io)
        println(io, "SCFTOPO_GOLDEN_CASES = Any[]")
        for e in entries
            println(io)
            println(io, "push!(SCFTOPO_GOLDEN_CASES, (name = ", repr(e.name), ", throws = ", repr(e.throws), ",")
            println(io, "    expected = ", repr(e.expected), "))")
        end
        println(io)
        println(io, "SCFTOPO_GOLDEN_CASES")
    end
end

cases = ONLY === nothing ? G.CASES : [c for c in G.CASES if first(c) in ONLY]
ONLY === nothing || length(cases) == length(ONLY) ||
    error("--only: unknown case(s) ", join(setdiff(ONLY, Set(first.(cases))), ", "))
total = @elapsed fresh = evaluate(cases)
entries = if ONLY === nothing
    fresh
else
    byname = Dict(e.name => e for e in fresh)
    [get(byname, e.name, (; name = e.name, throws = e.throws, expected = e.expected))
     for e in include(OUTFILE)]
end
write_golden(OUTFILE, entries)

# Round trip: every entry must read back with identical values and leaf types.
loaded = include(OUTFILE)
length(loaded) == length(entries) ||
    error("round trip: $(length(loaded)) entries read back, $(length(entries)) written")
for (a, b) in zip(loaded, entries)
    a.name == b.name && a.throws == b.throws && G.identical(a.expected, b.expected) ||
        error("round trip failed for case $(b.name)")
end

println("Wrote $(length(entries)) cases ($(count(e -> e.throws !== nothing, entries)) throwing) to ",
        "$OUTFILE ($(filesize(OUTFILE)) bytes) in $(round(total; digits = 1)) s")
