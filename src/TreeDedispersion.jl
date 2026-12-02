"""
Taylor (1974) tree dedispersion of radio dynamic spectra into a DM transform
([`treedd`](@ref)), as in SIGPROC's `tree`, with the channels optionally
regridded first to make dispersion sweeps straight, and with coarser levels in
time to reach higher DMs. Runs on a tiled, multithreaded engine driven by a
precomputed [`TreePlan`](@ref), on whole arrays or block by block
([`TreeDedisperser`](@ref)).
"""
module TreeDedispersion

export TreeDedisperser, TreePlan, treedd, treedd!, dms, ndms, nlevels, nsamples, process!, reset!

include("plan.jl")
include("kernels.jl")
include("engine.jl")
include("transpose.jl")
include("stream.jl")

"""
    treedd(I, fₕ, Δf, δt; regrid = true, ntree, dmₕ, nlevels)

Tree dedispersion of the `nf × nt` dynamic spectrum `I`: a vector with one
`nsamples × ndms` matrix per level, each column the time series at one DM.
`fₕ` is the centre of the highest channel (the first row of `I`), `Δf` the
total bandwidth (both in MHz), and `δt` the sampling time (in seconds). See
[`TreePlan`](@ref) for the keywords and the DMs.
"""
treedd(I::AbstractMatrix, fₕ, Δf, δt; kw...) = treedd(I, TreePlan(fₕ, Δf, size(I, 1), δt; kw...))

"""
    treedd!(outs, I, fₕ, Δf, δt; regrid = true, ntree, dmₕ, nlevels)

In-place version of the plan-free [`treedd`](@ref).
"""
treedd!(outs::AbstractVector{<:AbstractMatrix}, I::AbstractMatrix, fₕ, Δf, δt; kw...) =
    treedd!(outs, I, TreePlan(fₕ, Δf, size(I, 1), δt; kw...))

end
