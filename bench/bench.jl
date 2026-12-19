# Benchmarks of the tree dedispersion engine on random 8-bit data.
#
# Run from the repository root with, for example:
#
#     julia --project=bench -t auto bench/bench.jl

using Pkg
# `[sources]` in bench/Project.toml needs Julia 1.11; before that, it is
# ignored and the registered release would be benchmarked instead.
VERSION < v"1.11" && Pkg.develop(; path = dirname(@__DIR__))
Pkg.instantiate()

using BenchmarkTools
using TreeDedispersion

const fₕ, Δf, δt = 498.4375, 200.0, 1.31072e-3

const CASES = [
    (nf = 256, nt = 2^18, ntree = 256, nlevels = 1),
    (nf = 1024, nt = 2^16, ntree = 1024, nlevels = 1),
    (nf = 1024, nt = 2^16, ntree = 1024, nlevels = 4),
    (nf = 4096, nt = 2^15, ntree = 4096, nlevels = 1),
]

println("Threads: ", Threads.nthreads())
for (; nf, nt, ntree, nlevels) in CASES
    It = rand(UInt8, nt, nf)
    plan = TreePlan(fₕ, Δf, nf, δt; ntree, nlevels)
    outs = [Matrix{Int32}(undef, nsamples(plan, nt, i), ndms(plan, i)) for i in 1:nlevels]
    t = @belapsed treedd!($outs, $(transpose(It)), $plan)
    # Channel-samples per DM trial that direct dedispersion would sum.
    rate = sum(nf * size(o, 1) * 2^(i - 1) * size(o, 2) for (i, o) in enumerate(outs)) / t
    println(
        plan,
        ", nt = ",
        nt,
        ": ",
        round(1.0e3t; sigdigits = 3),
        " ms (",
        round(rate / 1.0e9; sigdigits = 3),
        " G effective channel-samples/s)",
    )
end
