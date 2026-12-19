"""
Taylor (1974) tree dedispersion of radio dynamic spectra into a DM transform
([`treedd`](@ref)), as in SIGPROC's `tree`, with the channels optionally
regridded first to make dispersion sweeps straight, and with coarser levels in
time to reach higher DMs. Runs on a tiled, multithreaded engine driven by a
precomputed [`TreePlan`](@ref), on whole arrays or block by block
([`Dedisperser`](@ref)).

[`treedd`](@ref) takes either a plain `nf × nt` matrix with its frequencies and
sampling time, or a TimeDomainRadioData `DynamicSpectrum`, which carries them and
gives one `DMTransform` per level.
"""
module TreeDedispersion

using DedispersionBase:
    KDM as 𝓓,
    AbstractDedisperser,
    AbstractDedispersionPlan,
    @dedispersion_api,
    @planforms,
    acctype,
    appendrows,
    chanfreq,
    checkband,
    dedisperse,
    dedisperse!,
    droprows!,
    tforeach,
    timefirst
using TimeDomainRadioData: DMTransform, DynamicSpectrum, fhigh, info, sampletime, starttime

import DedispersionBase:
    Dedisperser, allocout, checkio, dedisperse_kernel!, process!, reset!, wrap
import TimeDomainRadioData: dms, nchans, ndms, nsamples

export Dedisperser, TreePlan, dedisperse, dedisperse!, dms, ndms, nlevels, nsamples
export process!, reset!, treedd, treedd!

include("plan.jl")
include("kernels.jl")
include("engine.jl")
include("stream.jl")
include("timedomain.jl")

@planforms TreePlan dmgrid = false
@dedispersion_api treedd treedd! TreePlan dmgrid = false

end
